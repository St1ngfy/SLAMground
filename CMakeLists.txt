cmake_minimum_required(VERSION 3.16)
project(RoboticsSimulator CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_CHRONO "Build with Project Chrono (requires container)" OFF)

# ─────────────────────────────────────────────────────────────────────────────
# CHRONO BUILD (inside uwsbel/projectchrono:latest container)
# ─────────────────────────────────────────────────────────────────────────────
if(USE_CHRONO)

  set(Chrono_DIR "/sbel/Desktop/chrono/install/lib/cmake/Chrono"
      CACHE PATH "Chrono CMake config dir (inside container)")
  set(EIGEN3_ROOT "/root/Packages/eigen-3.4.0"
      CACHE PATH "Eigen3 header root (inside container)")

  find_package(Chrono REQUIRED
      COMPONENTS Irrlicht
      CONFIG
      HINTS ${Chrono_DIR}
  )

  if(NOT Chrono_FOUND)
      message(FATAL_ERROR
          "Chrono not found. Configure from inside the container:\n"
          "  podman run --rm --entrypoint /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 \\\n"
          "    -v \$(pwd):/workspace:z uwsbel/projectchrono:latest \\\n"
          "    /bin/bash -c 'cmake -S /workspace -B /workspace/build_chrono -G Ninja -DUSE_CHRONO=ON ...'")
  endif()

  message(STATUS "Chrono ${CHRONO_VERSION} found")
  message(STATUS "  Include dirs : ${CHRONO_INCLUDE_DIRS}")
  message(STATUS "  Libraries    : ${CHRONO_LIBRARIES}")

  separate_arguments(CHRONO_CXX_FLAGS_LIST UNIX_COMMAND "${CHRONO_CXX_FLAGS}")
  add_compile_options(${CHRONO_CXX_FLAGS_LIST} -Wall -Wextra -O2 -Wno-maybe-uninitialized -Wno-unused-parameter)

  include_directories(
      ${CMAKE_SOURCE_DIR}/include
      ${CHRONO_INCLUDE_DIRS}
      ${EIGEN3_ROOT}
  )

  # ── Locate actual Chrono shared libraries (chrono-config.cmake does not
  #    resolve CHRONO_LIB_NAMES for single-config generators like Ninja) ────────
  set(CHRONO_INSTALL_LIB "/sbel/Desktop/chrono/install/lib")
  foreach(lib_name ${CHRONO_LIB_NAMES})
    find_library(chrono_lib_${lib_name}
      NAMES ${lib_name}
      PATHS ${CHRONO_INSTALL_LIB}
      NO_DEFAULT_PATH
    )
    if(chrono_lib_${lib_name})
      list(APPEND CHRONO_RESOLVED_LIBS ${chrono_lib_${lib_name}})
    else()
      message(WARNING "Chrono library not found: ${lib_name}")
    endif()
  endforeach()

  # ── Chrono main executable ─────────────────────────────────────────────────
  add_executable(robotics_simulator_chrono
      src/main_chrono.cpp
  )

  # Apply Chrono linker flags (contains -L path to chrono install lib dir)
  separate_arguments(CHRONO_LINK_FLAGS_LIST UNIX_COMMAND "${CHRONO_LINKER_FLAGS}")
  target_link_options(robotics_simulator_chrono PRIVATE ${CHRONO_LINK_FLAGS_LIST})

  target_link_libraries(robotics_simulator_chrono PRIVATE
      ${CHRONO_RESOLVED_LIBS}
      ${CHRONO_LIBRARIES}
      /usr/lib/x86_64-linux-gnu/libIrrlicht.so
  )

  if(CHRONO_DLLS)
    foreach(DLL ${CHRONO_DLLS})
      add_custom_command(TARGET robotics_simulator_chrono POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLL} $<TARGET_FILE_DIR:robotics_simulator_chrono>
      )
    endforeach()
  endif()

  # On Linux, set RPATH so binary finds libChronoEngine*.so at runtime
  set_target_properties(robotics_simulator_chrono PROPERTIES
    INSTALL_RPATH "/sbel/Desktop/chrono/install/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
  )

  # ── Headless unit tests (no Chrono dependency — uses standalone RigidBody.hpp) ──
  enable_testing()
  add_executable(test_all
      tests/test_motion_model.cpp
  )
  target_include_directories(test_all PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN3_ROOT}
  )
  target_compile_options(test_all PRIVATE -O2)
  target_link_libraries(test_all PRIVATE -lm)
  add_test(NAME unit_tests COMMAND test_all)

  file(COPY ${CMAKE_SOURCE_DIR}/config DESTINATION ${CMAKE_BINARY_DIR})

  message(STATUS "USE_CHRONO=ON: targets = robotics_simulator_chrono, test_all")

# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE BUILD (host system, uses custom RigidBody.hpp + FreeGLUT)
# ─────────────────────────────────────────────────────────────────────────────
else()

  # Paths for locally extracted packages (see README)
  set(LOCAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
  set(EIGEN_INC    "${LOCAL_ROOT}/eigen_tmp/usr/include/eigen3")
  set(STDCPP_INC   "${LOCAL_ROOT}/stdcpp_tmp/usr/include/c++/15")
  set(STDCPP_ARCH  "${STDCPP_INC}/x86_64-redhat-linux")
  set(FREEGLUT_INC "${LOCAL_ROOT}/freeglut_tmp/usr/include")
  set(GLU_INC      "${LOCAL_ROOT}/glu_tmp/usr/include")
  set(CC1PLUS_DIR  "${LOCAL_ROOT}/gcc_tmp/usr/libexec/gcc/x86_64-redhat-linux/15")

  add_compile_options(
      -B${CC1PLUS_DIR}
      -I${STDCPP_INC} -I${STDCPP_ARCH}
      -Wall -Wextra -O2
  )
  add_link_options(
      -B${CC1PLUS_DIR}
      -I${STDCPP_INC} -I${STDCPP_ARCH}
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
      -lm
  )

  include_directories(
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
      ${FREEGLUT_INC}
      ${GLU_INC}
  )

  add_executable(robotics_simulator
      src/main.cpp
  )
  target_link_options(robotics_simulator PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(robotics_simulator PRIVATE
      /usr/lib64/libglut.so.3
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
      -lm -lpthread
  )

  enable_testing()
  add_executable(test_all
      tests/test_motion_model.cpp
  )
  target_link_options(test_all PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_all PRIVATE -lm)
  add_test(NAME unit_tests COMMAND test_all)

  # Environment module tests (no display, no Chrono, no GLUT)
  add_executable(test_terrain_grid
      tests/test_terrain_grid.cpp
  )
  target_include_directories(test_terrain_grid PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_terrain_grid PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_terrain_grid PRIVATE -lm)
  add_test(NAME env_tests COMMAND test_terrain_grid)

  # Deformable terrain tests (Task 01 — no display, no Chrono, no GLUT)
  add_executable(test_deformable_terrain
      tests/test_deformable_terrain.cpp
  )
  target_include_directories(test_deformable_terrain PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_deformable_terrain PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_deformable_terrain PRIVATE -lm)
  add_test(NAME deformable_terrain_tests COMMAND test_deformable_terrain)

  # Standalone steering test (requires RigidBody + MobileRobot, no display)
  add_executable(test_steering
      tests/test_steering.cpp
  )
  target_link_options(test_steering PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_steering PRIVATE -lm)
  add_test(NAME steering_tests COMMAND test_steering)

  # Prototype regression tests (SimulationManager2, AnalyticsBuffer, etc., no display)
  add_executable(test_prototype
      tests/test_prototype.cpp
  )
  target_link_options(test_prototype PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_prototype PRIVATE -lm)
  # SceneVisualizer includes freeglut.h for declarations; link the actual lib
  target_link_libraries(test_prototype PRIVATE
      /usr/lib64/libglut.so.3
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
  )
  add_test(NAME prototype_tests COMMAND test_prototype)

  # Task 02: Global simulation clock and time-speed tests
  add_executable(test_sim_clock
      tests/test_sim_clock.cpp
  )
  target_include_directories(test_sim_clock PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_sim_clock PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_sim_clock PRIVATE -lm)
  # SimulationManager2 uses SceneVisualizer which includes freeglut headers
  target_link_libraries(test_sim_clock PRIVATE
      /usr/lib64/libglut.so.3
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
  )
  add_test(NAME sim_clock_tests COMMAND test_sim_clock)

  # Task 03: Stochastic spatial field engine tests (no display, no GLUT)
  add_executable(test_stochastic_field
      tests/test_stochastic_field.cpp
  )
  target_include_directories(test_stochastic_field PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_stochastic_field PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_stochastic_field PRIVATE -lm)
  add_test(NAME stochastic_field_tests COMMAND test_stochastic_field)

  # Task 04: Stochastic terrain maps tests (no display, no GLUT)
  add_executable(test_stochastic_maps
      tests/test_stochastic_maps.cpp
  )
  target_include_directories(test_stochastic_maps PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_stochastic_maps PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_stochastic_maps PRIVATE -lm)
  add_test(NAME stochastic_map_tests COMMAND test_stochastic_maps)

  # Task 05: Standard City procedural generation tests (no display, no GLUT)
  add_executable(test_standard_city
      tests/test_standard_city.cpp
  )
  target_include_directories(test_standard_city PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_link_options(test_standard_city PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_standard_city PRIVATE -lm)
  add_test(NAME standard_city_tests COMMAND test_standard_city)

  # Task 06: Lake Map and SWE water tests (no display, no GLUT)
  # WaterVisualizer.hpp includes GL/gl.h but it is never instantiated in this
  # test; the include guard is satisfied by linking the GL stub library.
  add_executable(test_lake
      tests/test_lake.cpp
  )
  target_include_directories(test_lake PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_lake PRIVATE -O2)
  target_link_options(test_lake PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_lake PRIVATE
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
      -lm
  )
  add_test(NAME lake_tests COMMAND test_lake)

  # Task 07: Environmental Effects tests (no display, no GLUT)
  # WaterVisualizer.hpp is transitively included; link GL stub.
  add_executable(test_effects
      tests/test_effects.cpp
  )
  target_include_directories(test_effects PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_effects PRIVATE -O2)
  target_link_options(test_effects PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_effects PRIVATE
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
      -lm
  )
  add_test(NAME effects_tests COMMAND test_effects)

  # Task 08: DataHub, Metadata, and Reproducible Experiment Suite
  # Requires GL/GLU for transitive WaterVisualizer.hpp inclusion.
  add_executable(test_datahub
      tests/test_datahub.cpp
  )
  target_include_directories(test_datahub PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_datahub PRIVATE -O2)
  target_link_options(test_datahub PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_datahub PRIVATE
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
      -lm
  )
  add_test(NAME datahub_tests COMMAND test_datahub)

  # Task 08: Final integration validation
  add_executable(test_integration
      tests/test_integration.cpp
  )
  target_include_directories(test_integration PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_integration PRIVATE -O2)
  target_link_options(test_integration PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_integration PRIVATE
      /usr/lib64/libGL.so
      /usr/lib64/libGLU.so.1
      -lm
  )
  add_test(NAME integration_tests COMMAND test_integration)

  # Assignment 003.02: SLAM Integration Core Architecture
  # Header-only subsystem; no GL/Eigen dependency — pure C++17 std only.
  add_executable(test_slam_integration
      tests/test_slam_integration.cpp
  )
  target_include_directories(test_slam_integration PRIVATE
      ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(test_slam_integration PRIVATE -O2)
  target_link_options(test_slam_integration PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_slam_integration PRIVATE -lm -lpthread)
  add_test(NAME slam_integration_tests COMMAND test_slam_integration)

  # Assignment 003.03: Simulation Scheduling and Lifecycle Integration
  # Header-only; requires SimClock, SimScheduler, SlamIntegrationManager, SimConfig.
  # No GL/Eigen dependency.
  add_executable(test_slam_scheduling
      tests/test_slam_scheduling.cpp
  )
  target_include_directories(test_slam_scheduling PRIVATE
      ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(test_slam_scheduling PRIVATE -O2)
  target_link_options(test_slam_scheduling PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_slam_scheduling PRIVATE -lm -lpthread)
  add_test(NAME slam_scheduling_tests COMMAND test_slam_scheduling)

  # Assignment 003.04: SLAM Integration Workspace and Component Registry
  # Header-only; pure C++17 std only — no GL/Eigen/GLUT dependency.
  add_executable(test_slam_workspace
      tests/test_slam_workspace.cpp
  )
  target_include_directories(test_slam_workspace PRIVATE
      ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(test_slam_workspace PRIVATE -O2)
  target_link_options(test_slam_workspace PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_slam_workspace PRIVATE -lm)
  add_test(NAME slam_workspace_tests COMMAND test_slam_workspace)

 # Assignment 003.05: Browser-Style Research Tab Management
 # Header-only; pure C++17 std only — no GL/Eigen/GLUT dependency.
 add_executable(test_slam_tabs
     tests/test_slam_tabs.cpp
 )
 target_include_directories(test_slam_tabs PRIVATE
     ${CMAKE_SOURCE_DIR}/include
 )
 target_compile_options(test_slam_tabs PRIVATE -O2)
 target_link_options(test_slam_tabs PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_slam_tabs PRIVATE -lm)
 add_test(NAME slam_tab_tests COMMAND test_slam_tabs)

 # Assignment 003.06: Context-Sensitive Keyboard Shortcut System
 # Header-only; pure C++17 std only — no GL/Eigen/GLUT dependency.
 add_executable(test_slam_shortcuts
     tests/test_slam_shortcuts.cpp
 )
 target_include_directories(test_slam_shortcuts PRIVATE
     ${CMAKE_SOURCE_DIR}/include
 )
 target_compile_options(test_slam_shortcuts PRIVATE -O2)
 target_link_options(test_slam_shortcuts PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_slam_shortcuts PRIVATE -lm)
 add_test(NAME slam_shortcut_tests COMMAND test_slam_shortcuts)

 # Assignment 003.07: Independent Research Split Views
 # Header-only; pure C++17 std only — no GL/Eigen/GLUT dependency.
 add_executable(test_slam_split_views
     tests/test_slam_split_views.cpp
 )
 target_include_directories(test_slam_split_views PRIVATE
     ${CMAKE_SOURCE_DIR}/include
 )
 target_compile_options(test_slam_split_views PRIVATE -O2)
 target_link_options(test_slam_split_views PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_slam_split_views PRIVATE -lm)
 add_test(NAME slam_split_view_tests COMMAND test_slam_split_views)

 # Assignment 003.08: Equipped Devices Architecture and Sensor Mounting
 # Header-only; requires Eigen (SE3Transform uses Eigen::Vector3d / Matrix3d).
 # No GL/GLUT dependency.
 add_executable(test_equipped_devices
     tests/test_equipped_devices.cpp
 )
 target_include_directories(test_equipped_devices PRIVATE
     ${CMAKE_SOURCE_DIR}/include
     ${EIGEN_INC}
 )
 target_compile_options(test_equipped_devices PRIVATE -O2)
 target_link_options(test_equipped_devices PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_equipped_devices PRIVATE -lm)
 add_test(NAME equipped_device_tests COMMAND test_equipped_devices)

 # Assignment 003.09: Simulated Motion Sensing and Odometry
 # Requires Eigen (WheelOdometrySensor uses ChBody which uses Eigen).
 # No GL/GLUT dependency.
 add_executable(test_odometry
     tests/test_odometry.cpp
 )
 target_include_directories(test_odometry PRIVATE
     ${CMAKE_SOURCE_DIR}/include
     ${EIGEN_INC}
 )
 target_compile_options(test_odometry PRIVATE -O2)
 target_link_options(test_odometry PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_odometry PRIVATE -lm -lpthread)
 add_test(NAME odometry_tests COMMAND test_odometry)

 # Assignment 003.10: Range-Bearing Landmark Observation Sensor
 # Requires Eigen (SE3Transform, sensor geometry).  No GL/GLUT dependency.
 add_executable(test_range_bearing
     tests/test_range_bearing.cpp
 )
 target_include_directories(test_range_bearing PRIVATE
     ${CMAKE_SOURCE_DIR}/include
     ${EIGEN_INC}
 )
 target_compile_options(test_range_bearing PRIVATE -O2)
 target_link_options(test_range_bearing PRIVATE
     -Wl,-rpath,/usr/lib64
     -Wl,/usr/lib64/libstdc++.so.6
 )
 target_link_libraries(test_range_bearing PRIVATE -lm -lpthread)
 add_test(NAME range_bearing_tests COMMAND test_range_bearing)

  # Assignment 003.12: EKF-SLAM Joint State and Motion Prediction
  # Requires Eigen (joint covariance, Jacobian). No GL/GLUT dependency.
  add_executable(test_ekf_slam_backend
      tests/test_ekf_slam_backend.cpp
  )
  target_include_directories(test_ekf_slam_backend PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_ekf_slam_backend PRIVATE -O2 -Wno-maybe-uninitialized)
  target_link_options(test_ekf_slam_backend PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_ekf_slam_backend PRIVATE -lm -lpthread)
  add_test(NAME ekf_slam_backend_tests COMMAND test_ekf_slam_backend)

  # Assignment 003.13: Landmark Initialization and EKF-SLAM State Augmentation
  # Requires Eigen (joint covariance, inverse obs Jacobians). No GL/GLUT dependency.
  add_executable(test_ekf_slam_landmark
      tests/test_ekf_slam_landmark.cpp
  )
  target_include_directories(test_ekf_slam_landmark PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_ekf_slam_landmark PRIVATE -O2 -Wno-maybe-uninitialized)
  target_link_options(test_ekf_slam_landmark PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_ekf_slam_landmark PRIVATE -lm -lpthread)
  add_test(NAME ekf_slam_landmark_tests COMMAND test_ekf_slam_landmark)

  # Assignment 003.14: EKF-SLAM Measurement Correction
  # Requires Eigen (joint covariance, observation Jacobians, Kalman gain, Joseph-form update).
  add_executable(test_ekf_slam_correction
      tests/test_ekf_slam_correction.cpp
  )
  target_include_directories(test_ekf_slam_correction PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_ekf_slam_correction PRIVATE -O2 -Wno-maybe-uninitialized)
  target_link_options(test_ekf_slam_correction PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_ekf_slam_correction PRIVATE -lm -lpthread)
  add_test(NAME ekf_slam_correction_tests COMMAND test_ekf_slam_correction)

  # Assignment 003.11: Equipped Devices Interface and Capability Management
  # Header-only; requires Eigen (SE3Transform), no GL/GLUT dependency.
  add_executable(test_equipped_devices_tab
      tests/test_equipped_devices_tab.cpp
  )
  target_include_directories(test_equipped_devices_tab PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_equipped_devices_tab PRIVATE -O2)
  target_link_options(test_equipped_devices_tab PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_equipped_devices_tab PRIVATE -lm -lpthread)
  add_test(NAME equipped_devices_tab_tests COMMAND test_equipped_devices_tab)

  # Assignment 003.15: Statistical Data Association and Landmark Discovery
  # Requires Eigen (joint covariance, Mahalanobis scoring). No GL/GLUT dependency.
  add_executable(test_data_association
      tests/test_data_association.cpp
  )
  target_include_directories(test_data_association PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_data_association PRIVATE -O2 -Wno-maybe-uninitialized)
  target_link_options(test_data_association PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_data_association PRIVATE -lm -lpthread)
  add_test(NAME data_association_tests COMMAND test_data_association)

  # Assignment 003.16: End-to-End EKF-SLAM Integration
  # Exercises SlamBaseplateScenario + EkfSlamBackend + RangeBearingSensor +
  # WheelOdometrySensor + SlamScheduledManager in a full simulation loop.
  # Requires Eigen (joint state, covariance). No GL/GLUT dependency.
  add_executable(test_ekf_slam_e2e
      tests/test_ekf_slam_e2e.cpp
  )
  target_include_directories(test_ekf_slam_e2e PRIVATE
      ${CMAKE_SOURCE_DIR}/include
      ${EIGEN_INC}
  )
  target_compile_options(test_ekf_slam_e2e PRIVATE -O2 -Wno-maybe-uninitialized)
  target_link_options(test_ekf_slam_e2e PRIVATE
      -Wl,-rpath,/usr/lib64
      -Wl,/usr/lib64/libstdc++.so.6
  )
  target_link_libraries(test_ekf_slam_e2e PRIVATE -lm -lpthread)
  add_test(NAME ekf_slam_e2e_tests COMMAND test_ekf_slam_e2e)

file(COPY ${CMAKE_SOURCE_DIR}/config DESTINATION ${CMAKE_BINARY_DIR})

  message(STATUS "USE_CHRONO=OFF: standalone build (FreeGLUT renderer)")
 message(STATUS "  Eigen:    ${EIGEN_INC}")
 message(STATUS "  FreeGLUT: ${FREEGLUT_INC}")

endif()
