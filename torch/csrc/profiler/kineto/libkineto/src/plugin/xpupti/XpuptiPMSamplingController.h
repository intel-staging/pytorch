/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <pti/pti_metrics.h>

#include "XpuptiDevices.h"
#include "XpuptiPMSamples.h"

namespace KINETO_NAMESPACE {

struct XpuptiPMSamplingConfig {
  int32_t deviceId;
  std::vector<std::string> metricNames;
  std::optional<std::chrono::nanoseconds> samplingInterval;
  // The torch.xpu devices in index order, so that deviceId counts them as
  // trace devices do; none keeps the Level Zero order.
  std::vector<XpuDeviceUuid> torchDevices;
};

// Time-based hardware metric sampling of one XPU device through PTI 1.3 or
// newer.
class XpuptiPMSamplingController final {
 public:
  explicit XpuptiPMSamplingController(XpuptiPMSamplingConfig config);
  XpuptiPMSamplingController(const XpuptiPMSamplingController&) = delete;
  XpuptiPMSamplingController& operator=(const XpuptiPMSamplingController&) =
      delete;
  ~XpuptiPMSamplingController();

  [[nodiscard]] bool prepare();
  void start();
  [[nodiscard]] bool stop();
  void pause();
  void resume();
  [[nodiscard]] std::vector<XpuptiPMSample> takeSamples();
  [[nodiscard]] const std::vector<std::string>& metricNames() const;
  [[nodiscard]] int32_t deviceId() const;
  // Why prepare() refused to sample, if it did.
  [[nodiscard]] const std::string& refusal() const;

 private:
  void selectDevice();
  void selectMetricGroup();
  void readSamples();

  XpuptiPMSamplingConfig config_;
  std::chrono::nanoseconds interval_;
  pti_device_handle_t device_{};
  pti_metrics_group_handle_t group_{};
  XpuptiPMSampleLayout layout_{};
  std::string refusal_;
  bool metricsEnabled_{false};
  bool prepared_{false};
  bool collecting_{false};
  // Also set by a pause before the start, so that collection starts paused.
  bool paused_{false};
  std::vector<XpuptiPMSample> samples_;
};

} // namespace KINETO_NAMESPACE
