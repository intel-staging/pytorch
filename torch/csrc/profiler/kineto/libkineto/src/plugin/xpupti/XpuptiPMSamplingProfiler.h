/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "IActivityProfiler.h"
#include "XpuptiPMSamplingController.h"

namespace libkineto {
struct CpuTraceBuffer;
}

namespace KINETO_NAMESPACE {

// Time-based hardware metric sampling on XPU, the counterpart of
// CuptiPMSamplingSession: same configuration keys, same trace output.
class XpuptiPMSamplingSession final
    : public libkineto::IActivityProfilerSession {
 public:
  explicit XpuptiPMSamplingSession(
      std::unique_ptr<IXpuptiPMSamplingController> controller);
  ~XpuptiPMSamplingSession() override;

  [[nodiscard]] bool prepare();
  void start() override;
  void toggleCollectionDynamic(bool enable) override;
  void stop() override;
  [[nodiscard]] std::vector<std::string> errors() override;
  void processTrace(libkineto::ActivityLogger& logger) override;
  void processTrace(
      libkineto::ActivityLogger& logger,
      libkineto::getLinkedActivityCallback getLinkedActivity,
      int64_t startTime,
      int64_t endTime) override;
  [[nodiscard]] std::unique_ptr<libkineto::DeviceInfo> getDeviceInfo() override;
  [[nodiscard]] std::vector<libkineto::ResourceInfo> getResourceInfos()
      override;
  [[nodiscard]] std::unique_ptr<libkineto::CpuTraceBuffer> getTraceBuffer()
      override;

 private:
  [[nodiscard]] std::unique_ptr<libkineto::CpuTraceBuffer> buildTraceBuffer();

  std::unique_ptr<IXpuptiPMSamplingController> controller_;
  std::unique_ptr<libkineto::CpuTraceBuffer> traceBuffer_;
};

} // namespace KINETO_NAMESPACE
