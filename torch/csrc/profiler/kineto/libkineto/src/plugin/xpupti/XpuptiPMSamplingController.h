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

class IXpuptiPMSamplingController {
 public:
  virtual ~IXpuptiPMSamplingController() = default;

  [[nodiscard]] virtual bool prepare() = 0;
  virtual void start() = 0;
  [[nodiscard]] virtual bool stop() = 0;
  virtual void pause() = 0;
  virtual void resume() = 0;
  [[nodiscard]] virtual std::vector<XpuptiPMSample> takeSamples() = 0;
  [[nodiscard]] virtual const std::vector<std::string>& metricNames() const = 0;
  [[nodiscard]] virtual int32_t deviceId() const = 0;
};

// Time-based hardware metric sampling of one XPU device through PTI 1.3 or
// newer.
class XpuptiPMSamplingController final : public IXpuptiPMSamplingController {
 public:
  explicit XpuptiPMSamplingController(XpuptiPMSamplingConfig config);
  XpuptiPMSamplingController(const XpuptiPMSamplingController&) = delete;
  XpuptiPMSamplingController& operator=(const XpuptiPMSamplingController&) =
      delete;
  ~XpuptiPMSamplingController() override;

  [[nodiscard]] bool prepare() override;
  void start() override;
  [[nodiscard]] bool stop() override;
  void pause() override;
  void resume() override;
  [[nodiscard]] std::vector<XpuptiPMSample> takeSamples() override;
  [[nodiscard]] const std::vector<std::string>& metricNames() const override;
  [[nodiscard]] int32_t deviceId() const override;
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
