/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiPMSamplingController.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <pti/pti_version.h>
#include <sycl/sycl.hpp>

#include "Logger.h"
#include "ThrowUtil.h"
#include "XpuptiProfilerMacros.h"
#include "XpuptiSyclDevices.h"

namespace KINETO_NAMESPACE {
namespace {

// PTI's default, and the CUDA PM sampling default as well.
constexpr std::chrono::nanoseconds kDefaultSamplingInterval =
    std::chrono::milliseconds{1};

using DeviceUuid = sycl::ext::intel::info::device::uuid::return_type;
static_assert(sizeof(pti_device_properties_t::_uuid) == sizeof(DeviceUuid));

// Why this PTI cannot sample, if it cannot. PTI reports time-based samples in
// the clock of its view records from 1.3 on; before, they carried the raw GPU
// timer.
std::optional<std::string> findPtiLimitation() {
#if !PTI_VERSION_AT_LEAST(1, 2)
  // Built without ptiMetricsEnable, which collection needs first.
  return "Kineto was built against PTI older than 1.2; it has to be built "
         "against PTI 1.2 or newer and run with PTI 1.3 or newer";
#else
  const pti_version version = ptiVersion();
  if (version._major < 1 || (version._major == 1 && version._minor < 3)) {
    return fmt::format(
        "it needs PTI 1.3 or newer, but PTI {}.{}.{} is loaded",
        version._major,
        version._minor,
        version._patch);
  }
  return std::nullopt;
#endif
}

} // namespace

XpuptiPMSamplingController::XpuptiPMSamplingController(
    XpuptiPMSamplingConfig config)
    : config_(std::move(config)),
      interval_(config_.samplingInterval.value_or(kDefaultSamplingInterval)) {}

XpuptiPMSamplingController::~XpuptiPMSamplingController() {
  // Disabling has to happen even if stopping failed, or metrics stay enabled
  // for the rest of the process.
  try {
    if (collecting_) {
      XPUPTI_CALL(ptiMetricsStopCollection(device_));
    }
  } catch (const std::exception& e) {
    LOG(WARNING) << "XPU PM sampling failed to stop: " << e.what();
  }
#if PTI_VERSION_AT_LEAST(1, 2)
  try {
    if (metricsEnabled_) {
      XPUPTI_CALL(ptiMetricsDisable(nullptr));
    }
  } catch (const std::exception& e) {
    LOG(WARNING) << "XPU PM sampling failed to disable metrics: " << e.what();
  }
#endif
}

bool XpuptiPMSamplingController::prepare() {
  // The same for every trace of the process, so said once.
  if (auto limitation = findPtiLimitation()) {
    refusal_ = std::move(*limitation);
    LOG_FIRST_N(ERROR, 1) << "XPU PM sampling is disabled: " << refusal_;
    return false;
  }
  if (std::cmp_greater(
          interval_.count(), std::numeric_limits<uint32_t>::max())) {
    refusal_ = fmt::format(
        "a sampling interval of {} ns is longer than the {} ns PTI supports",
        interval_.count(),
        std::numeric_limits<uint32_t>::max());
    LOG(ERROR) << "XPU PM sampling is disabled: " << refusal_;
    return false;
  }
  try {
#if PTI_VERSION_AT_LEAST(1, 2)
    const pti_result enabled = ptiMetricsEnable(nullptr);
    if (enabled == PTI_ERROR_METRICS_RUNTIME_ENABLE_UNSUPPORTED) {
      refusal_ =
          "the GPU driver cannot enable metrics while the process runs; "
          "start it with ZET_ENABLE_METRICS=1";
      LOG_FIRST_N(ERROR, 1) << "XPU PM sampling is disabled: " << refusal_;
      return false;
    }
    XPUPTI_CALL(enabled);
    metricsEnabled_ = true;
#endif
    selectDevice();
    selectMetricGroup();

    pti_metrics_group_collection_params_t params{};
    params._struct_size = sizeof(params);
    params._group_handle = group_;
    params._sampling_interval = static_cast<uint32_t>(interval_.count());
    XPUPTI_CALL(ptiMetricsConfigureCollection(device_, &params, 1));
    prepared_ = true;
    return true;
  } catch (const std::exception& e) {
    refusal_ = e.what();
    LOG(ERROR) << "XPU PM sampling is disabled: " << refusal_;
    return false;
  }
}

void XpuptiPMSamplingController::selectDevice() {
  const auto devices = enumerateXpuDevices(config_.torchDevices);
  if (config_.deviceId < 0 ||
      std::cmp_greater_equal(config_.deviceId, devices.size())) {
    KINETO_THROW(
        std::runtime_error,
        fmt::format(
            "XPU device {} is out of range; {} XPU device(s) available",
            config_.deviceId,
            devices.size()));
  }
  const auto& device = devices[static_cast<size_t>(config_.deviceId)];
  // PTI aborts the process when it collects on a device with sub-devices.
  if (hasSubDevices(device)) {
    KINETO_THROW(
        std::runtime_error,
        fmt::format(
            "XPU device {} has sub-devices, which cannot be sampled; "
            "ZE_FLAT_DEVICE_HIERARCHY=FLAT exposes them as devices",
            config_.deviceId));
  }
  if (!device.has(sycl::aspect::ext_intel_device_info_uuid)) {
    KINETO_THROW(
        std::runtime_error,
        fmt::format("XPU device {} reports no UUID", config_.deviceId));
  }
  const auto uuid = device.get_info<sycl::ext::intel::info::device::uuid>();

  uint32_t count = 0;
  XPUPTI_CALL(ptiMetricsGetDevices(nullptr, &count));
  std::vector<pti_device_properties_t> metricDevices(count);
  XPUPTI_CALL(ptiMetricsGetDevices(metricDevices.data(), &count));
  const auto it = std::ranges::find_if(
      metricDevices, [&uuid](const pti_device_properties_t& d) {
        return std::ranges::equal(uuid, d._uuid);
      });
  if (it == metricDevices.end()) {
    KINETO_THROW(
        std::runtime_error,
        fmt::format(
            "XPU device {} does not support metric collection",
            config_.deviceId));
  }
  device_ = it->_handle;
}

void XpuptiPMSamplingController::selectMetricGroup() {
  uint32_t count = 0;
  XPUPTI_CALL(ptiMetricsGetMetricGroups(device_, nullptr, &count));
  std::vector<pti_metrics_group_properties_t> groups(count);
  XPUPTI_CALL(ptiMetricsGetMetricGroups(device_, groups.data(), &count));

  // Metrics that some group has only as a non-numeric value.
  std::unordered_set<std::string> nonNumeric;
  for (const auto& group : groups) {
    if (group._type != PTI_METRIC_GROUP_TYPE_TIME_BASED ||
        group._metric_count == 0) {
      continue;
    }
    std::vector<pti_metric_properties_t> metrics(group._metric_count);
    XPUPTI_CALL(ptiMetricsGetMetricsProperties(group._handle, metrics.data()));
    if (auto layout = findXpuptiPMSampleLayout(
            metrics, config_.metricNames, nonNumeric)) {
      group_ = group._handle;
      layout_ = std::move(*layout);
      LOG(INFO) << "XPU PM sampling on device " << config_.deviceId
                << " uses metric group " << group._name;
      return;
    }
  }
  KINETO_THROW(
      std::runtime_error,
      fmt::format(
          "no time-based metric group of XPU device {} has all of: {}{}",
          config_.deviceId,
          fmt::join(config_.metricNames, ", "),
          nonNumeric.empty() ? ""
                             : fmt::format(
                                   " (without a numeric value: {})",
                                   fmt::join(nonNumeric, ", "))));
}

void XpuptiPMSamplingController::start() {
  if (!prepared_ || collecting_) {
    return;
  }
  try {
    if (paused_) {
      XPUPTI_CALL(ptiMetricsStartCollectionPaused(device_));
    } else {
      XPUPTI_CALL(ptiMetricsStartCollection(device_));
    }
    collecting_ = true;
  } catch (const std::exception& e) {
    LOG(ERROR) << "XPU PM sampling failed to start: " << e.what();
  }
}

void XpuptiPMSamplingController::pause() {
  if (paused_) {
    return;
  }
  if (!collecting_) {
    paused_ = true;
    return;
  }
  try {
    XPUPTI_CALL(ptiMetricsPauseCollection(device_));
    paused_ = true;
  } catch (const std::exception& e) {
    LOG(ERROR) << "XPU PM sampling failed to pause: " << e.what();
  }
}

void XpuptiPMSamplingController::resume() {
  if (!paused_) {
    return;
  }
  if (!collecting_) {
    paused_ = false;
    return;
  }
  try {
    XPUPTI_CALL(ptiMetricsResumeCollection(device_));
    paused_ = false;
  } catch (const std::exception& e) {
    LOG(ERROR) << "XPU PM sampling failed to resume: " << e.what();
  }
}

bool XpuptiPMSamplingController::stop() {
  if (!collecting_) {
    return false;
  }
  try {
    // Until the collection is stopped, the destructor still has to stop it.
    XPUPTI_CALL(ptiMetricsStopCollection(device_));
  } catch (const std::exception& e) {
    LOG(ERROR) << "XPU PM sampling failed to stop: " << e.what();
    return false;
  }
  collecting_ = false;
  paused_ = false;
  try {
    readSamples();
  } catch (const std::exception& e) {
    LOG(ERROR) << "XPU PM sampling failed to read the samples: " << e.what();
    samples_.clear();
  }
  return true;
}

void XpuptiPMSamplingController::readSamples() {
  uint32_t count = 0;
  const pti_result result =
      ptiMetricsGetCalculatedData(device_, group_, nullptr, &count);
  // The first sample arrives a few milliseconds after the start, so a shorter
  // trace has none.
  if (result == PTI_ERROR_METRICS_NO_DATA_COLLECTED) {
    samples_.clear();
    return;
  }
  XPUPTI_CALL(result);
  std::vector<pti_value_t> values(count);
  XPUPTI_CALL(
      ptiMetricsGetCalculatedData(device_, group_, values.data(), &count));
  // PTI may have filled fewer values than it first counted.
  values.resize(std::min<size_t>(count, values.size()));
  samples_ = buildXpuptiPMSamples(values, layout_, interval_);
}

std::vector<XpuptiPMSample> XpuptiPMSamplingController::takeSamples() {
  return std::exchange(samples_, {});
}

const std::vector<std::string>& XpuptiPMSamplingController::metricNames()
    const {
  return config_.metricNames;
}

int32_t XpuptiPMSamplingController::deviceId() const {
  return config_.deviceId;
}

const std::string& XpuptiPMSamplingController::refusal() const {
  return refusal_;
}

} // namespace KINETO_NAMESPACE
