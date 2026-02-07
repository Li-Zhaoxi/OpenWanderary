#include <string>

#include <gtest/gtest.h>

#include "wanderary/utils/path.h"

TEST(PATH, extname) {
  EXPECT_EQ(wdr::path::extname("path/to/file.txt"), ".txt");
  EXPECT_EQ(wdr::path::extname("path/to/file.txt.json"), ".json");
  EXPECT_EQ(wdr::path::extname("path/to.png/file.txt.json"), ".json");
}

TEST(PATH, MakeDir) {
  {
    const std::string dir1 = "./test_dir";
    wdr::path::rm(dir1);

    EXPECT_TRUE(wdr::path::mkdir(dir1));
  }

  {
    const std::string dir2 = "./test_dir2/sub_dir";
    wdr::path::rm(dir2);
    EXPECT_TRUE(wdr::path::mkdir(dir2));
  }
}
