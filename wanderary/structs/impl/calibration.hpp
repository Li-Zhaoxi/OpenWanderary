#pragma once

#include <wanderary/structs/calibration.h>

namespace wdr {

template <typename T>
const T* CalibrationManager::GetSensorParms(SensorNameID sensor_id) const {
  const auto it = sensor_params_.find(sensor_id);
  CHECK(it != sensor_params_.end())
      << "无法找到目标传感器: " << SensorNameID2str(sensor_id);
  const auto& sensor = it->second;

  auto res = dynamic_cast<const T*>(sensor.get());
  CHECK(res != nullptr);
  return res;
}

}  // namespace wdr
