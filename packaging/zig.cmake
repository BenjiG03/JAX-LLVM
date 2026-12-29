# Toolchain file of CMake for the Zig compiler, which can build the runtime library for all platforms on any computer.
#
# ``ZIG`` is the path of the compiler and ``ZIG_TARGET`` the platform, for example ``aarch64-linux-gnu.2.27``: the
# number is the oldest version of glibc that the library has to work with.
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ZIG ZIG_TARGET)
string(REGEX MATCH "^([^-]+)-([^-]+)" _ ${ZIG_TARGET})
set(CMAKE_SYSTEM_PROCESSOR ${CMAKE_MATCH_1})
if(CMAKE_MATCH_2 STREQUAL "windows")
  set(CMAKE_SYSTEM_NAME Windows)
else()
  set(CMAKE_SYSTEM_NAME Linux)
endif()
foreach(language C CXX)
  set(CMAKE_${language}_COMPILER_TARGET ${ZIG_TARGET})
  set(CMAKE_${language}_ARCHIVE_CREATE "${ZIG} ar qc <TARGET> <OBJECTS>")
  set(CMAKE_${language}_ARCHIVE_FINISH "${ZIG} ranlib <TARGET>")
endforeach()
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-s")  # omit debugging information
set(CMAKE_C_COMPILER ${ZIG} cc)
set(CMAKE_CXX_COMPILER ${ZIG} c++)
set(CMAKE_RC_COMPILER ${ZIG})  # CMake demands one for Windows, but there are no resources
