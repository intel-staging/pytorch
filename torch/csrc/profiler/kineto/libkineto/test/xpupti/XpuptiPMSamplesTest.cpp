/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "src/plugin/xpupti/XpuptiPMSamples.h"

using namespace KINETO_NAMESPACE;

namespace {

constexpr std::chrono::nanoseconds kInterval{100};

pti_value_t u64(uint64_t value) {
  pti_value_t v{};
  v.ui64 = value;
  return v;
}

pti_value_t f32(float value) {
  pti_value_t v{};
  v.fp32 = value;
  return v;
}

pti_metric_properties_t metric(const char* name, pti_metric_value_type type) {
  pti_metric_properties_t properties{};
  properties._name = name;
  properties._value_type = type;
  return properties;
}

const std::vector<pti_metric_properties_t> kGroup{
    metric("GpuTime", PTI_METRIC_VALUE_TYPE_UINT64),
    metric("QueryBeginTime", PTI_METRIC_VALUE_TYPE_UINT64),
    metric("XVE_ACTIVE", PTI_METRIC_VALUE_TYPE_FLOAT32),
    metric("ReportReason", PTI_METRIC_VALUE_TYPE_STRING),
    metric("XVE_STALL", PTI_METRIC_VALUE_TYPE_FLOAT32),
};

} // namespace

TEST(XpuptiPMSampleLayoutTest, PicksRequestedMetricsInOrder) {
  std::unordered_set<std::string> nonNumeric;
  const std::vector<std::string> names{"XVE_STALL", "GpuTime", "XVE_ACTIVE"};
  const auto layout = findXpuptiPMSampleLayout(kGroup, names, nonNumeric);
  ASSERT_TRUE(layout.has_value());
  EXPECT_EQ(layout->groupMetricCount, 5);
  EXPECT_EQ(layout->timestampColumn, 1);
  ASSERT_TRUE(layout->duration.has_value());
  EXPECT_EQ(layout->duration->index, 0);
  ASSERT_EQ(layout->metrics.size(), 3);
  EXPECT_EQ(layout->metrics[0].index, 4);
  EXPECT_EQ(layout->metrics[1].index, 0);
  EXPECT_EQ(layout->metrics[2].index, 2);
  EXPECT_EQ(layout->metrics[2].type, PTI_METRIC_VALUE_TYPE_FLOAT32);
  EXPECT_TRUE(nonNumeric.empty());
}

TEST(XpuptiPMSampleLayoutTest, NeedsEveryRequestedMetric) {
  std::unordered_set<std::string> nonNumeric;
  const std::vector<std::string> names{"XVE_ACTIVE", "NotAMetric"};
  EXPECT_FALSE(findXpuptiPMSampleLayout(kGroup, names, nonNumeric));
  EXPECT_TRUE(nonNumeric.empty());
}

TEST(XpuptiPMSampleLayoutTest, NeedsQueryBeginTime) {
  const std::vector<pti_metric_properties_t> group{
      metric("GpuTime", PTI_METRIC_VALUE_TYPE_UINT64),
      metric("XVE_ACTIVE", PTI_METRIC_VALUE_TYPE_FLOAT32)};
  std::unordered_set<std::string> nonNumeric;
  const std::vector<std::string> names{"XVE_ACTIVE"};
  EXPECT_FALSE(findXpuptiPMSampleLayout(group, names, nonNumeric));
}

TEST(XpuptiPMSampleLayoutTest, RefusesAMetricWithoutANumericValue) {
  std::unordered_set<std::string> nonNumeric;
  const std::vector<std::string> names{"ReportReason"};
  EXPECT_FALSE(findXpuptiPMSampleLayout(kGroup, names, nonNumeric));
  EXPECT_EQ(nonNumeric, (std::unordered_set<std::string>{"ReportReason"}));
}

TEST(XpuptiPMSamplesTest, CoverTheIntervalBeforeTheirTimestamp) {
  // [value, QueryBeginTime, GpuTime]: the timestamp ends the interval and
  // GpuTime, shorter than the time between samples here, is its length.
  const XpuptiPMSampleLayout layout{
      3,
      1,
      XpuptiPMColumn{2, PTI_METRIC_VALUE_TYPE_UINT64},
      {{0, PTI_METRIC_VALUE_TYPE_FLOAT32}}};
  const std::vector<pti_value_t> values{
      f32(1.5f), u64(1'100), u64(40), f32(2.5f), u64(1'200), u64(40)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 2);
  EXPECT_EQ(samples[0].startTime, 1'060);
  EXPECT_EQ(samples[0].endTime, 1'100);
  EXPECT_EQ(samples[1].startTime, 1'160);
  EXPECT_EQ(samples[1].endTime, 1'200);
  EXPECT_EQ(samples[0].values, (std::vector<double>{1.5}));
  EXPECT_EQ(samples[1].values, (std::vector<double>{2.5}));
}

TEST(XpuptiPMSamplesTest, PicksRequestedColumnsInOrder) {
  // A group of three metrics: [value, timestamp, value]; we want 2 then 0.
  const XpuptiPMSampleLayout layout{
      3,
      1,
      std::nullopt,
      {{2, PTI_METRIC_VALUE_TYPE_UINT64}, {0, PTI_METRIC_VALUE_TYPE_FLOAT32}}};
  const std::vector<pti_value_t> values{f32(1.5f), u64(1'000), u64(7)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 1);
  EXPECT_EQ(samples[0].values, (std::vector<double>{7.0, 1.5}));
}

TEST(XpuptiPMSamplesTest, ReadsNarrowIntegersFromTheLowBytes) {
  const XpuptiPMSampleLayout layout{
      3,
      0,
      std::nullopt,
      {{1, PTI_METRIC_VALUE_TYPE_UINT8}, {2, PTI_METRIC_VALUE_TYPE_UINT16}}};
  const std::vector<pti_value_t> values{
      u64(1'000), u64(0xAB00 | 7), u64(0xAB'0000 | 0x1234)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 1);
  EXPECT_EQ(samples[0].values, (std::vector<double>{7.0, 0x1234}));
}

TEST(XpuptiPMSamplesTest, WithoutGpuTimeStartWhereThePreviousEnded) {
  const XpuptiPMSampleLayout layout{1, 0, std::nullopt, {}};
  const std::vector<pti_value_t> values{u64(1'000), u64(1'090), u64(1'200)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 3);
  // The first one is taken to span one sampling interval.
  EXPECT_EQ(samples[0].startTime, 900);
  EXPECT_EQ(samples[1].startTime, 1'000);
  EXPECT_EQ(samples[2].startTime, 1'090);
  EXPECT_EQ(samples[2].endTime, 1'200);
}

TEST(XpuptiPMSamplesTest, DropsRowsPTILeftEmpty) {
  // PTI counts skipped samples too and leaves their rows zeroed at the end.
  const XpuptiPMSampleLayout layout{
      3,
      0,
      XpuptiPMColumn{1, PTI_METRIC_VALUE_TYPE_UINT64},
      {{2, PTI_METRIC_VALUE_TYPE_UINT64}}};
  const std::vector<pti_value_t> values{
      u64(1'100),
      u64(100),
      u64(1),
      u64(1'200),
      u64(100),
      u64(2),
      u64(0),
      u64(0),
      u64(0)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 2);
  EXPECT_EQ(samples[1].endTime, 1'200);
  EXPECT_EQ(samples[1].values, (std::vector<double>{2.0}));
}

TEST(XpuptiPMSamplesTest, DropsSamplesWithNonFiniteValues) {
  const XpuptiPMSampleLayout layout{
      2, 0, std::nullopt, {{1, PTI_METRIC_VALUE_TYPE_FLOAT32}}};
  const std::vector<pti_value_t> values{
      u64(1'000),
      f32(1.0f),
      u64(1'100),
      f32(std::numeric_limits<float>::quiet_NaN()),
      u64(1'200),
      f32(3.0f)};

  const auto samples = buildXpuptiPMSamples(values, layout, kInterval);
  ASSERT_EQ(samples.size(), 2);
  EXPECT_EQ(samples[0].endTime, 1'000);
  // The dropped sample still ends where the next one starts.
  EXPECT_EQ(samples[1].startTime, 1'100);
  EXPECT_EQ(samples[1].values, (std::vector<double>{3.0}));
}

TEST(XpuptiPMSamplesTest, IgnoresALayoutThatDoesNotFitTheGroup) {
  const XpuptiPMSampleLayout layout{
      2, 0, std::nullopt, {{2, PTI_METRIC_VALUE_TYPE_UINT64}}};
  const std::vector<pti_value_t> values{u64(1'000), u64(1), u64(2)};

  EXPECT_TRUE(buildXpuptiPMSamples(values, layout, kInterval).empty());
}
