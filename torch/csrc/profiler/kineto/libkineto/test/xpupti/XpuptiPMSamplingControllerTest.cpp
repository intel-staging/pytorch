/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "src/plugin/xpupti/XpuptiPMSamplingController.h"
#include "src/plugin/xpupti/XpuptiProfilerMacros.h"
#include "src/plugin/xpupti/XpuptiSyclDevices.h"
#include "test/xpupti/compute/XpuptiScopeProfilerCompute.h"

#include <pti/pti_view.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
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

TEST_F(XpuptiPMSamplingControllerTest, SamplesFallInsideTheCollectionWindow) {
  KN::XpuptiPMSamplingController controller(
      {0, {"GpuTime", "XVE_ACTIVE"}, kInterval});
  ASSERT_TRUE(controller.prepare()) << controller.refusal();
  const auto before = static_cast<int64_t>(ptiViewGetTimestamp());
  controller.start();
  ComputeOnXpu(256, 20);
  // The first sample arrives a few milliseconds after the start.
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  ASSERT_TRUE(controller.stop());
  const auto after = static_cast<int64_t>(ptiViewGetTimestamp());

  const auto samples = controller.takeSamples();
  ASSERT_FALSE(samples.empty());
  const int64_t interval =
      std::chrono::duration_cast<std::chrono::nanoseconds>(kInterval).count();
  // A sample covers the interval before its timestamp, which for the first
  // one can reach back before the start.
  EXPECT_GE(samples.front().startTime, before - interval);
  EXPECT_LE(samples.back().endTime, after);
  std::vector<int64_t> durations;
  for (size_t i = 0; i < samples.size(); ++i) {
    durations.push_back(samples[i].endTime - samples[i].startTime);
    EXPECT_GT(durations.back(), 0);
    EXPECT_EQ(samples[i].values.size(), 2);
    if (i > 0) {
      // In order and not overlapping, within the error of PTI's clock
      // conversion; a sample PTI dropped leaves a gap.
      EXPECT_GE(samples[i].startTime, samples[i - 1].endTime - 1'000);
    }
  }
  // Reports the hardware triggers itself, e.g. at a context switch, end some
  // samples off the interval, and the hardware rounds the interval to a power
  // of two of timer ticks, so only the typical sample is near it.
  std::ranges::nth_element(durations, durations.begin() + durations.size() / 2);
  const int64_t median = durations[durations.size() / 2];
  EXPECT_GE(median, interval / 2);
  EXPECT_LE(median, interval * 2);
}

TEST_F(XpuptiPMSamplingControllerTest, StartsPausedIfPausedBeforeTheStart) {
  KN::XpuptiPMSamplingController controller({0, {"GpuTime"}, kInterval});
  ASSERT_TRUE(controller.prepare()) << controller.refusal();
  controller.pause();
  controller.start();
  ComputeOnXpu(256, 20);
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  ASSERT_TRUE(controller.stop());
  EXPECT_TRUE(controller.takeSamples().empty());
}
