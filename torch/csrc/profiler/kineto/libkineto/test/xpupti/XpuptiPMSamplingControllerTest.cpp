/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "src/plugin/xpupti/XpuptiPMSamplingController.h"
#include "src/plugin/xpupti/XpuptiProfilerMacros.h"
#include "src/plugin/xpupti/XpuptiSyclDevices.h"

#include <gtest/gtest.h>

#include <chrono>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace KN = KINETO_NAMESPACE;

namespace {

constexpr std::chrono::microseconds kInterval{100};

// Whether this PTI reports samples in trace time; with an older one the
// controller refuses to sample.
bool ptiCanSample() {
#if PTI_VERSION_AT_LEAST(1, 2)
  const pti_version version = ptiVersion();
  return version._major > 1 || (version._major == 1 && version._minor >= 3);
#else
  return false;
#endif
}

bool countersAccessible() {
  for (const char* path :
       {"/proc/sys/dev/xe/observation_paranoid",
        "/proc/sys/dev/i915/perf_stream_paranoid"}) {
    std::ifstream file(path);
    int value = 1;
    if (file >> value && value == 0) {
      return true;
    }
  }
  return false;
}

// Why sampling cannot work in this process, if it cannot.
std::optional<std::string> findSamplingLimitation() {
  if (!ptiCanSample()) {
    return "this PTI cannot sample";
  }
  if (!countersAccessible()) {
    return "GPU performance counters are not accessible";
  }
#if PTI_VERSION_AT_LEAST(1, 2)
  // A driver that cannot enable metrics while the process runs needs
  // ZET_ENABLE_METRICS=1 from the start.
  if (const pti_result enabled = ptiMetricsEnable(nullptr);
      enabled == PTI_ERROR_METRICS_RUNTIME_ENABLE_UNSUPPORTED) {
    return "the GPU driver needs ZET_ENABLE_METRICS=1";
  } else if (enabled == PTI_SUCCESS) {
    ptiMetricsDisable(nullptr);
  }
#endif
  return std::nullopt;
}

bool firstDeviceHasSubDevices() {
  const auto devices = KN::enumerateXpuDevices({});
  return !devices.empty() && KN::hasSubDevices(devices.front());
}

bool contains(std::string_view text, std::string_view part) {
  return text.find(part) != std::string_view::npos;
}

// Runs only where device 0 can be sampled, so a refusal has the reason under
// test.
class XpuptiPMSamplingControllerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (const auto limitation = findSamplingLimitation()) {
      GTEST_SKIP() << *limitation;
    }
    if (firstDeviceHasSubDevices()) {
      GTEST_SKIP() << "XPU device 0 has sub-devices";
    }
  }
};

} // namespace

TEST(XpuptiPMSamplingControllerPtiTest, RefusesAPtiThatCannotSample) {
  if (ptiCanSample()) {
    GTEST_SKIP() << "this PTI can sample";
  }
  // It hands out the samples on the raw GPU timer, so sampling is refused
  // before any counter is touched.
  KN::XpuptiPMSamplingController controller({0, {"GpuTime"}, kInterval});
  EXPECT_FALSE(controller.prepare());
  EXPECT_TRUE(contains(controller.refusal(), "PTI 1.3 or newer"))
      << controller.refusal();
}

TEST(XpuptiPMSamplingControllerDeviceTest, RefusesADeviceWithSubDevices) {
  if (const auto limitation = findSamplingLimitation()) {
    GTEST_SKIP() << *limitation;
  }
  if (!firstDeviceHasSubDevices()) {
    GTEST_SKIP() << "XPU device 0 has no sub-devices";
  }
  // PTI would abort the process when collecting on it.
  KN::XpuptiPMSamplingController controller({0, {"GpuTime"}, kInterval});
  EXPECT_FALSE(controller.prepare());
  EXPECT_TRUE(contains(controller.refusal(), "has sub-devices"))
      << controller.refusal();
}

TEST_F(XpuptiPMSamplingControllerTest, PreparesForMetricsOfOneGroup) {
  KN::XpuptiPMSamplingController controller(
      {0, {"GpuTime", "XVE_ACTIVE"}, kInterval});
  EXPECT_TRUE(controller.prepare()) << controller.refusal();
}

TEST_F(XpuptiPMSamplingControllerTest, RefusesAMetricNoGroupHas) {
  KN::XpuptiPMSamplingController controller(
      {0, {"GpuTime", "NotAMetric"}, kInterval});
  EXPECT_FALSE(controller.prepare());
  EXPECT_TRUE(contains(controller.refusal(), "has all of: GpuTime, NotAMetric"))
      << controller.refusal();
}

TEST_F(XpuptiPMSamplingControllerTest, RefusesADeviceOutOfRange) {
  KN::XpuptiPMSamplingController controller({1 << 20, {"GpuTime"}, kInterval});
  EXPECT_FALSE(controller.prepare());
  EXPECT_TRUE(contains(controller.refusal(), "is out of range"))
      << controller.refusal();
}

TEST_F(XpuptiPMSamplingControllerTest, RefusesAnIntervalPtiCannotTake) {
  KN::XpuptiPMSamplingController controller(
      {0, {"GpuTime"}, std::chrono::seconds{5}});
  EXPECT_FALSE(controller.prepare());
  EXPECT_TRUE(contains(controller.refusal(), "sampling interval"))
      << controller.refusal();
}
