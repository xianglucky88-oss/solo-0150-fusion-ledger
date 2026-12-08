def registry(sensors):
    result = {}
    for sensor in sensors:
        if sensor.name in result:
            raise ValueError(f'duplicate sensor {sensor.name!r}')
        result[sensor.name] = sensor
    return result
