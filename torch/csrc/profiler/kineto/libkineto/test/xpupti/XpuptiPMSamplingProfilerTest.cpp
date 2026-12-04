/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "include/Config.h"
#include "src/output_membuf.h"
#include "src/plugin/xpupti/XpuptiPMSamplingProfiler.h"

using namespace KINETO_NAMESPACE;

namespace {

class MockXpuptiPMSamplingController final
    : public IXpuptiPMSamplingController {
 public:
  MockXpuptiPMSamplingController(
      int32_t deviceId,
      std::vector<std::string> metricNames,
      std::vector<XpuptiPMSample> samples)
      : deviceId_(deviceId),
        metricNames_(std::move(metricNames)),
        samples_(std::move(samples)) {}

  bool prepare() override {
    ++prepareCalls;
    return prepareResult;
  }

  void start() override {
    ++startCalls;
  }

  bool stop() override {
    ++stopCalls;
    return stopResult;
  }

  void pause() override {
    ++pauseCalls;
  }

  void resume() override {
    ++resumeCalls;
  }

  std::vector<XpuptiPMSample> takeSamples() override {
    ++takeSamplesCalls;
    return std::exchange(samples_, {});
  }

  const std::vector<std::string>& metricNames() const override {
    return metricNames_;
  }

  int32_t deviceId() const override {
    return deviceId_;
  }

  bool prepareResult{true};
  bool stopResult{true};
  int prepareCalls{0};
  int startCalls{0};
  int stopCalls{0};
  int pauseCalls{0};
  int resumeCalls{0};
  int takeSamplesCalls{0};

 private:
  int32_t deviceId_;
  std::vector<std::string> metricNames_;
  std::vector<XpuptiPMSample> samples_;
};

// A profiler whose sessions get a mock controller; counts how many it made
// and keeps the configuration of the last one.
struct ProfilerWithMock {
  int controllersMade{0};
  bool prepareResult{true};
  std::optional<XpuptiPMSamplingConfig> lastConfig;
  XpuptiPMSamplingProfiler profiler{[this](const XpuptiPMSamplingConfig& c) {
    ++controllersMade;
    lastConfig = c;
    auto controller = std::make_unique<MockXpuptiPMSamplingController>(
        c.deviceId, c.metricNames, std::vector<XpuptiPMSample>{});
    controller->prepareResult = prepareResult;
    return controller;
  }};
};

const std::set<ActivityType> kHardwareCounters{ActivityType::HARDWARE_COUNTERS};

std::unique_ptr<Config> parseConfig(const std::string& text) {
  auto config = std::make_unique<Config>();
  config->parse(text);
  return config;
}

} // namespace

TEST(XpuptiPMSamplingSessionTest, BuildsHardwareCounterActivities) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      1,
      std::vector<std::string>{"XVE_ACTIVE", "GpuTime"},
      std::vector<XpuptiPMSample>{
          XpuptiPMSample{100, 120, {12.5, 1000.0}},
          XpuptiPMSample{120, 150, {50.0, 2000.0}},
      });
  auto* controllerPtr = controller.get();
  XpuptiPMSamplingSession session(std::move(controller));
  session.start();
  session.stop();
  EXPECT_EQ(controllerPtr->startCalls, 1);
  EXPECT_EQ(controllerPtr->stopCalls, 1);

  Config config;
  MemoryTraceLogger logger(config);
  session.processTrace(logger);
  const auto* activities = logger.traceActivities();
  ASSERT_EQ(activities->size(), 2);

  const auto& first = *activities->at(0);
  EXPECT_EQ(first.type(), ActivityType::HARDWARE_COUNTERS);
  EXPECT_EQ(first.name(), "XPUPTI PM Sampling");
  EXPECT_EQ(first.deviceId(), 1);
  EXPECT_EQ(first.timestamp(), 100);
  EXPECT_EQ(first.duration(), 20);
  ASSERT_EQ(first.counterValues().size(), 2);
  EXPECT_EQ(first.counterValues()[0].first, "XVE_ACTIVE");
  EXPECT_DOUBLE_EQ(first.counterValues()[0].second, 12.5);
  EXPECT_EQ(first.counterValues()[1].first, "GpuTime");
  EXPECT_DOUBLE_EQ(first.counterValues()[1].second, 1000.0);

  auto buffer = session.getTraceBuffer();
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(buffer->span.startTime, 100);
  EXPECT_EQ(buffer->span.endTime, 150);
}

TEST(XpuptiPMSamplingSessionTest, TrimsSamplesToTraceWindow) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      0,
      std::vector<std::string>{"XVE_ACTIVE"},
      std::vector<XpuptiPMSample>{
          XpuptiPMSample{90, 110, {1.0}},
          XpuptiPMSample{120, 130, {2.0}},
          XpuptiPMSample{140, 160, {3.0}},
      });
  XpuptiPMSamplingSession session(std::move(controller));
  session.stop();

  Config config;
  MemoryTraceLogger logger(config);
  session.processTrace(logger, {}, 100, 150);
  const auto* activities = logger.traceActivities();
  ASSERT_EQ(activities->size(), 1);
  EXPECT_EQ(activities->at(0)->timestamp(), 120);

  auto buffer = session.getTraceBuffer();
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(buffer->span.startTime, 120);
  EXPECT_EQ(buffer->span.endTime, 130);
}

TEST(XpuptiPMSamplingSessionTest, TogglingCollectionPausesSampling) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      0, std::vector<std::string>{"XVE_ACTIVE"}, std::vector<XpuptiPMSample>{});
  auto* controllerPtr = controller.get();
  XpuptiPMSamplingSession session(std::move(controller));

  session.toggleCollectionDynamic(false);
  EXPECT_EQ(controllerPtr->pauseCalls, 1);
  session.toggleCollectionDynamic(true);
  EXPECT_EQ(controllerPtr->resumeCalls, 1);
}

TEST(XpuptiPMSamplingSessionTest, ReportsPreparationFailure) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      0, std::vector<std::string>{"XVE_ACTIVE"}, std::vector<XpuptiPMSample>{});
  controller->prepareResult = false;
  auto* controllerPtr = controller.get();
  XpuptiPMSamplingSession session(std::move(controller));

  EXPECT_FALSE(session.prepare());
  EXPECT_EQ(controllerPtr->prepareCalls, 1);
}

TEST(XpuptiPMSamplingSessionTest, SkipsSamplesWithTheWrongNumberOfValues) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      0,
      std::vector<std::string>{"XVE_ACTIVE", "GpuTime"},
      std::vector<XpuptiPMSample>{
          XpuptiPMSample{100, 120, {1.0}},
          XpuptiPMSample{120, 140, {2.0, 20.0}},
      });
  XpuptiPMSamplingSession session(std::move(controller));
  session.stop();

  Config config;
  MemoryTraceLogger logger(config);
  session.processTrace(logger);
  const auto* activities = logger.traceActivities();
  ASSERT_EQ(activities->size(), 1);
  EXPECT_EQ(activities->at(0)->timestamp(), 120);
}

TEST(XpuptiPMSamplingSessionTest, InactiveStopDoesNotBuildTrace) {
  auto controller = std::make_unique<MockXpuptiPMSamplingController>(
      0,
      std::vector<std::string>{"XVE_ACTIVE"},
      std::vector<XpuptiPMSample>{XpuptiPMSample{100, 120, {1.0}}});
  controller->stopResult = false;
  auto* controllerPtr = controller.get();
  XpuptiPMSamplingSession session(std::move(controller));

  session.stop();

  EXPECT_EQ(controllerPtr->stopCalls, 1);
  EXPECT_EQ(controllerPtr->takeSamplesCalls, 0);
  EXPECT_EQ(session.getTraceBuffer(), nullptr);
}

TEST(XpuptiPMSamplingProfilerTest, CreatesASessionForAValidRequest) {
  ProfilerWithMock mock;
  EXPECT_NE(
      mock.profiler.configure(
          kHardwareCounters,
          *parseConfig("PERFORMANCE_METRICS=XVE_ACTIVE,GpuTime\n"
                       "PERFORMANCE_METRICS_DEVICE_ID=2\n"
                       "PERFORMANCE_METRICS_SAMPLING_INTERVAL_MS=0.5")),
      nullptr);
  EXPECT_EQ(mock.controllersMade, 1);
  ASSERT_TRUE(mock.lastConfig.has_value());
  EXPECT_EQ(mock.lastConfig->deviceId, 2);
  EXPECT_EQ(
      mock.lastConfig->metricNames,
      (std::vector<std::string>{"XVE_ACTIVE", "GpuTime"}));
  EXPECT_EQ(
      mock.lastConfig->samplingInterval,
      std::chrono::nanoseconds{std::chrono::microseconds{500}});
}

TEST(XpuptiPMSamplingProfilerTest, NeedsMetrics) {
  ProfilerWithMock mock;
  EXPECT_EQ(
      mock.profiler.configure(
          kHardwareCounters, *parseConfig("PERFORMANCE_METRICS_DEVICE_ID=0")),
      nullptr);
  EXPECT_EQ(mock.controllersMade, 0);
}

TEST(XpuptiPMSamplingProfilerTest, NeedsADevice) {
  ProfilerWithMock mock;
  EXPECT_EQ(
      mock.profiler.configure(
          kHardwareCounters, *parseConfig("PERFORMANCE_METRICS=XVE_ACTIVE")),
      nullptr);
  EXPECT_EQ(mock.controllersMade, 0);
}

TEST(XpuptiPMSamplingProfilerTest, RefusesToRunWithScopeProfiler) {
  ProfilerWithMock mock;
  const std::set<ActivityType> activities{
      ActivityType::CONCURRENT_KERNEL, ActivityType::XPU_SCOPE_PROFILER};
  EXPECT_EQ(
      mock.profiler.configure(
          activities,
          *parseConfig("PERFORMANCE_METRICS=XVE_ACTIVE\n"
                       "PERFORMANCE_METRICS_DEVICE_ID=0")),
      nullptr);
  EXPECT_EQ(mock.controllersMade, 0);
}

TEST(XpuptiPMSamplingProfilerTest, DropsASessionThatFailsToPrepare) {
  ProfilerWithMock mock;
  mock.prepareResult = false;
  EXPECT_EQ(
      mock.profiler.configure(
          kHardwareCounters,
          *parseConfig("PERFORMANCE_METRICS=XVE_ACTIVE\n"
                       "PERFORMANCE_METRICS_DEVICE_ID=0")),
      nullptr);
  EXPECT_EQ(mock.controllersMade, 1);
}
