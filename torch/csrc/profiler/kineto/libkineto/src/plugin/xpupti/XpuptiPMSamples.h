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
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include <pti/pti_metrics.h>

namespace KINETO_NAMESPACE {

// One time-based sample, in trace time (the PTI view time domain).
struct XpuptiPMSample {
  int64_t startTime;
  int64_t endTime;
  std::vector<double> values; // In the order of the requested metric names.
};

// A metric of a group: its index in a sample, and the type of its value.
struct XpuptiPMColumn {
  uint32_t index;
  pti_metric_value_type type;
};

// Where the requested metrics sit in a sample of the chosen metric group.
struct XpuptiPMSampleLayout {
  uint32_t groupMetricCount;
  // QueryBeginTime, which despite its name ends the interval a sample covers.
  uint32_t timestampColumn;
  // GpuTime, the length of that interval, if the group has it.
  std::optional<XpuptiPMColumn> duration;
  // The requested metrics, in the order they were asked for.
  std::vector<XpuptiPMColumn> metrics;
};

// The layout of the samples of a time-based metric group with these metric
// properties, if the group has QueryBeginTime and every requested metric with
// a numeric value. Requested metrics the group has only with a non-numeric
// value are added to nonNumeric.
[[nodiscard]] std::optional<XpuptiPMSampleLayout> findXpuptiPMSampleLayout(
    std::span<const pti_metric_properties_t> groupMetrics,
    std::span<const std::string> metricNames,
    std::unordered_set<std::string>& nonNumeric);

// Turns the flat output of ptiMetricsGetCalculatedData into samples covering
// [QueryBeginTime - GpuTime, QueryBeginTime]. Without GpuTime a sample starts
// where the previous one ended, the first one interval before its end. Rows
// PTI left empty and samples with a non-finite value are dropped.
[[nodiscard]] std::vector<XpuptiPMSample> buildXpuptiPMSamples(
    std::span<const pti_value_t> values,
    const XpuptiPMSampleLayout& layout,
    std::chrono::nanoseconds samplingInterval);

} // namespace KINETO_NAMESPACE
