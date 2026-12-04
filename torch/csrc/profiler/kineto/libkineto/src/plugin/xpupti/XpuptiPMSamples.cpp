/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiPMSamples.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "Logger.h"
#include "XpuptiProfilerMacros.h"

namespace KINETO_NAMESPACE {
namespace {

// The metric that timestamps each time-based sample, and the one that holds
// the length of the interval the sample covers.
constexpr std::string_view kTimestampMetric = "QueryBeginTime";
constexpr std::string_view kDurationMetric = "GpuTime";

bool isNumeric(pti_metric_value_type type) {
  switch (type) {
    case PTI_METRIC_VALUE_TYPE_UINT32:
    case PTI_METRIC_VALUE_TYPE_UINT64:
    case PTI_METRIC_VALUE_TYPE_FLOAT32:
    case PTI_METRIC_VALUE_TYPE_FLOAT64:
    case PTI_METRIC_VALUE_TYPE_BOOL8:
#if PTI_VERSION_AT_LEAST(0, 11)
    case PTI_METRIC_VALUE_TYPE_UINT8:
    case PTI_METRIC_VALUE_TYPE_UINT16:
#endif
      return true;
    default:
      return false;
  }
}

double convertToDouble(const pti_value_t& value, pti_metric_value_type type) {
  switch (type) {
    case PTI_METRIC_VALUE_TYPE_UINT32:
      return value.ui32;
    case PTI_METRIC_VALUE_TYPE_UINT64:
      return static_cast<double>(value.ui64);
    case PTI_METRIC_VALUE_TYPE_FLOAT32:
      return value.fp32;
    case PTI_METRIC_VALUE_TYPE_FLOAT64:
      return value.fp64;
    case PTI_METRIC_VALUE_TYPE_BOOL8:
      return value.b8 ? 1.0 : 0.0;
#if PTI_VERSION_AT_LEAST(0, 11)
    // pti_value_t has no narrower member; PTI copies the whole 64-bit value
    // container, of which only the low bytes are set.
    case PTI_METRIC_VALUE_TYPE_UINT8:
      return static_cast<double>(value.ui64 & 0xFF);
    case PTI_METRIC_VALUE_TYPE_UINT16:
      return static_cast<double>(value.ui64 & 0xFFFF);
#endif
    default:
      return std::numeric_limits<double>::quiet_NaN();
  }
}

bool isInRow(const XpuptiPMSampleLayout& layout) {
  const auto inRow = [&layout](uint32_t index) {
    return index < layout.groupMetricCount;
  };
  return inRow(layout.timestampColumn) &&
      (!layout.duration || inRow(layout.duration->index)) &&
      std::ranges::all_of(layout.metrics, inRow, &XpuptiPMColumn::index);
}

} // namespace

std::optional<XpuptiPMSampleLayout> findXpuptiPMSampleLayout(
    std::span<const pti_metric_properties_t> groupMetrics,
    std::span<const std::string> metricNames,
    std::unordered_set<std::string>& nonNumeric) {
  std::unordered_map<std::string_view, XpuptiPMColumn> columnOf;
  for (uint32_t i = 0; i < groupMetrics.size(); ++i) {
    if (groupMetrics[i]._name != nullptr) {
      columnOf.emplace(
          groupMetrics[i]._name,
          XpuptiPMColumn{i, groupMetrics[i]._value_type});
    }
  }

  const auto timestamp = columnOf.find(kTimestampMetric);
  if (timestamp == columnOf.end()) {
    return std::nullopt;
  }
  XpuptiPMSampleLayout layout{
      static_cast<uint32_t>(groupMetrics.size()),
      timestamp->second.index,
      std::nullopt,
      {}};
  if (const auto duration = columnOf.find(kDurationMetric);
      duration != columnOf.end() && isNumeric(duration->second.type)) {
    layout.duration = duration->second;
  }
  for (const auto& name : metricNames) {
    const auto column = columnOf.find(name);
    if (column == columnOf.end()) {
      return std::nullopt;
    }
    if (!isNumeric(column->second.type)) {
      nonNumeric.insert(name);
      return std::nullopt;
    }
    layout.metrics.push_back(column->second);
  }
  return layout;
}

std::vector<XpuptiPMSample> buildXpuptiPMSamples(
    std::span<const pti_value_t> values,
    const XpuptiPMSampleLayout& layout,
    std::chrono::nanoseconds samplingInterval) {
  std::vector<XpuptiPMSample> samples;
  if (!isInRow(layout)) {
    LOG(ERROR) << "XPU PM sample layout does not fit its metric group";
    return samples;
  }
  const size_t count = values.size() / layout.groupMetricCount;
  samples.reserve(count);
  int64_t previousEnd = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto row =
        values.subspan(i * layout.groupMetricCount, layout.groupMetricCount);
    // PTI stores the timestamp as 64 bits whatever the metric's type.
    const auto end = static_cast<int64_t>(row[layout.timestampColumn].ui64);
    // PTI leaves the rows of samples it skips empty and stamps 0 on those
    // whose time it could not convert; the timestamps of the others only grow.
    if (end <= 0 || (previousEnd != 0 && end <= previousEnd)) {
      continue;
    }
    int64_t start =
        previousEnd != 0 ? previousEnd : end - samplingInterval.count();
    if (layout.duration) {
      const double duration =
          convertToDouble(row[layout.duration->index], layout.duration->type);
      if (std::isfinite(duration) && duration > 0 &&
          duration < static_cast<double>(end)) {
        start = end - static_cast<int64_t>(duration);
      }
    }
    previousEnd = end;

    XpuptiPMSample sample{start, end, {}};
    sample.values.reserve(layout.metrics.size());
    for (const auto& metric : layout.metrics) {
      sample.values.push_back(convertToDouble(row[metric.index], metric.type));
    }
    if (!std::ranges::all_of(
            sample.values, [](double value) { return std::isfinite(value); })) {
      LOG_FIRST_N(WARNING, 3)
          << "XPU PM sample contains a non-finite metric value";
      continue;
    }
    samples.push_back(std::move(sample));
  }
  return samples;
}

} // namespace KINETO_NAMESPACE
