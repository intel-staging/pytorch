/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiPMSamplingProfiler.h"

#include <algorithm>
#include <set>
#include <string>
#include <utility>

#include "ActivityType.h"
#include "Config.h"
#include "Logger.h"
#include "XpuptiScopeProfilerConfig.h"
#include "libkineto.h"
#include "output_base.h"

namespace KINETO_NAMESPACE {
namespace {

const std::string kProfilerName{"XPUPTI PM Sampling"};
const std::set<libkineto::ActivityType> kSupportedActivities{
    libkineto::ActivityType::HARDWARE_COUNTERS};

} // namespace

XpuptiPMSamplingSession::XpuptiPMSamplingSession(
    std::unique_ptr<IXpuptiPMSamplingController> controller)
    : controller_(std::move(controller)) {}

XpuptiPMSamplingSession::~XpuptiPMSamplingSession() = default;

bool XpuptiPMSamplingSession::prepare() {
  return controller_->prepare();
}

void XpuptiPMSamplingSession::start() {
  controller_->start();
}

void XpuptiPMSamplingSession::toggleCollectionDynamic(bool enable) {
  if (enable) {
    controller_->resume();
  } else {
    controller_->pause();
  }
}

void XpuptiPMSamplingSession::stop() {
  if (controller_->stop()) {
    traceBuffer_ = buildTraceBuffer();
  }
}

std::vector<std::string> XpuptiPMSamplingSession::errors() {
  // GenericActivityProfiler does not consume child profiler errors; the
  // controller logs failures directly.
  return {};
}

void XpuptiPMSamplingSession::processTrace(libkineto::ActivityLogger& logger) {
  if (!traceBuffer_) {
    return;
  }
  for (const auto& activity : traceBuffer_->activities) {
    logger.handleActivity(libkineto::CpuTraceBuffer::toRef(activity));
  }
}

void XpuptiPMSamplingSession::processTrace(
    libkineto::ActivityLogger& logger,
    libkineto::getLinkedActivityCallback /*getLinkedActivity*/,
    int64_t startTime,
    int64_t endTime) {
  if (!traceBuffer_) {
    return;
  }

  // Drop samples that are not fully contained in [startTime, endTime].
  auto& activities = traceBuffer_->activities;
  std::erase_if(activities, [startTime, endTime](const auto& activity) {
    return activity->startTime < startTime || activity->endTime > endTime;
  });

  if (activities.empty()) {
    traceBuffer_->span.startTime = startTime;
    traceBuffer_->span.endTime = endTime;
  } else {
    traceBuffer_->span.startTime = activities.front()->startTime;
    traceBuffer_->span.endTime = activities.front()->endTime;
    for (const auto& activity : activities) {
      traceBuffer_->span.startTime =
          std::min(traceBuffer_->span.startTime, activity->startTime);
      traceBuffer_->span.endTime =
          std::max(traceBuffer_->span.endTime, activity->endTime);
    }
  }

  processTrace(logger);
}

std::unique_ptr<libkineto::DeviceInfo> XpuptiPMSamplingSession::
    getDeviceInfo() {
  return nullptr;
}

std::vector<libkineto::ResourceInfo> XpuptiPMSamplingSession::
    getResourceInfos() {
  return {};
}

std::unique_ptr<libkineto::CpuTraceBuffer> XpuptiPMSamplingSession::
    getTraceBuffer() {
  return std::move(traceBuffer_);
}

std::unique_ptr<libkineto::CpuTraceBuffer> XpuptiPMSamplingSession::
    buildTraceBuffer() {
  auto buffer = std::make_unique<libkineto::CpuTraceBuffer>();
  buffer->span = libkineto::TraceSpan{0, 0, kProfilerName};

  const auto samples = controller_->takeSamples();
  const auto& metricNames = controller_->metricNames();
  for (const auto& sample : samples) {
    if (sample.values.size() != metricNames.size()) {
      continue;
    }
    if (buffer->activities.empty()) {
      buffer->span.startTime = sample.startTime;
      buffer->span.endTime = sample.endTime;
    } else {
      buffer->span.startTime =
          std::min(buffer->span.startTime, sample.startTime);
      buffer->span.endTime = std::max(buffer->span.endTime, sample.endTime);
    }

    buffer->emplace_activity(
        buffer->span,
        libkineto::ActivityType::HARDWARE_COUNTERS,
        kProfilerName);
    auto& activity = *buffer->activities.back();
    activity.startTime = sample.startTime;
    activity.endTime = sample.endTime;
    activity.device = controller_->deviceId();
    for (size_t i = 0; i < metricNames.size(); ++i) {
      activity.addCounterValue(metricNames[i], sample.values[i]);
    }
  }

  return buffer;
}

XpuptiPMSamplingProfiler::XpuptiPMSamplingProfiler()
    : XpuptiPMSamplingProfiler([](const XpuptiPMSamplingConfig& config) {
        return std::make_unique<XpuptiPMSamplingController>(config);
      }) {}

XpuptiPMSamplingProfiler::XpuptiPMSamplingProfiler(
    ControllerFactory makeController)
    : makeController_(std::move(makeController)) {}

const std::string& XpuptiPMSamplingProfiler::name() const {
  return kProfilerName;
}

const std::set<libkineto::ActivityType>& XpuptiPMSamplingProfiler::
    availableActivities() const {
  return kSupportedActivities;
}

std::unique_ptr<libkineto::IActivityProfilerSession> XpuptiPMSamplingProfiler::
    configure(
        const std::set<libkineto::ActivityType>& activityTypes,
        const libkineto::Config& config) {
  // A trace that asked for no device activity leaves the GPU alone.
  if (!config.deviceTracingEnabled()) {
    return nullptr;
  }
  const auto& metricNames = config.performanceMetricNames();
  if (metricNames.empty()) {
    return nullptr;
  }

  const auto deviceId = config.performanceMetricsDeviceId();
  if (deviceId < 0) {
    LOG(WARNING) << "XPU PM sampling requires a nonnegative "
                    "PERFORMANCE_METRICS_DEVICE_ID";
    return nullptr;
  }

  // Both collections use the same hardware metric domain, and when they run
  // together the per-kernel results come back empty without an error.
  if (activityTypes.contains(libkineto::ActivityType::XPU_SCOPE_PROFILER)) {
    LOG(ERROR) << "XPU PM sampling cannot run together with the XPU scope "
                  "profiler (per-kernel metrics); not sampling";
    return nullptr;
  }

  const XpuptiPMSamplingConfig pmConfig{
      deviceId,
      metricNames,
      config.performanceMetricsSamplingInterval(),
      XpuptiScopeProfilerConfig::torchDeviceUuids(config)};
  auto session =
      std::make_unique<XpuptiPMSamplingSession>(makeController_(pmConfig));
  if (!session->prepare()) {
    return nullptr;
  }
  return session;
}

std::unique_ptr<libkineto::IActivityProfilerSession> XpuptiPMSamplingProfiler::
    configure(
        int64_t /*startTimeMs*/,
        int64_t /*durationMs*/,
        const std::set<libkineto::ActivityType>& activityTypes,
        const libkineto::Config& config) {
  // The parent profiler drives collection through start() and stop(), so the
  // timing arguments are not needed.
  return configure(activityTypes, config);
}

} // namespace KINETO_NAMESPACE
