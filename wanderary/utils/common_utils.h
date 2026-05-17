#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <wanderary/utils/enum_traits.h>

ENUM_NUMBERED_REGISTER(CompressType,               //
                       ((kUnknown, 0, "unknown"))  //
                       ((kZLIB, 1, "zlib"))        //
)
ENUM_CONVERSION_REGISTER(CompressType, CompressType::kUnknown, "unknown")

namespace wdr {

template <typename KeyType, typename ValueType>
bool contains(const std::map<KeyType, ValueType>& map, const KeyType& key) {
  return map.find(key) != map.end();
}

template <typename KeyType>
bool contains(const std::set<KeyType>& map, const KeyType& key) {
  return map.find(key) != map.end();
}

// 计算字符串的 CRC32C 校验和
uint32_t ExtendAbslCRC32c(uint32_t init_crc, const char* buf, size_t size);

// 编码
void EncodeRawData(const std::string_view& raw, CompressType compress_type,
                   std::vector<unsigned char>* compressed);

// 解码
void DecodeCompressedData(const std::string_view& compressed,
                          CompressType compress_type,
                          std::vector<unsigned char>* decompressed);

}  // namespace wdr
