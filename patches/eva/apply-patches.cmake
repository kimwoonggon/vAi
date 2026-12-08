# Applies patches/eva/*.patch to the EVA submodule (external/eva) at configure time.
#
# The submodule stays at its upstream commit; vAi's EVA changes live as patch files in
# this repository (see patches/eva/README.md). Each configure brings the checkout to
# "upstream + every patch": a patch already applied is skipped, a missing one is applied,
# and one that neither applies nor is already there stops the configure.

function(vai_apply_eva_patches eva_dir patch_dir)
    file(GLOB patches "${patch_dir}/*.patch")
    list(SORT patches)
    if(NOT patches)
        return()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${patches})
    # The files the patches touch too: a checkout that resets them (back to upstream) makes the
    # next build configure again, which applies the patches before anything compiles.
    foreach(patch IN LISTS patches)
        file(STRINGS "${patch}" touched REGEX "^diff --git a/")
        foreach(line IN LISTS touched)
            string(REGEX REPLACE "^diff --git a/([^ ]+) .*" "\\1" path "${line}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${eva_dir}/${path}")
        endforeach()
    endforeach()
    find_package(Git REQUIRED)

    # The series is applied in order, so the last one reversing cleanly means all are in.
    list(GET patches -1 last)
    execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${last}"
                    WORKING_DIRECTORY "${eva_dir}" RESULT_VARIABLE all_in OUTPUT_QUIET ERROR_QUIET)
    if(all_in EQUAL 0)
        message(STATUS "[vAi] EVA patches: all applied")
        return()
    endif()

    foreach(patch IN LISTS patches)
        get_filename_component(name "${patch}" NAME)
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply --check "${patch}"
                        WORKING_DIRECTORY "${eva_dir}" RESULT_VARIABLE can_apply OUTPUT_QUIET ERROR_VARIABLE why)
        if(can_apply EQUAL 0)
            execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${patch}"
                            WORKING_DIRECTORY "${eva_dir}" RESULT_VARIABLE applied ERROR_VARIABLE why)
            if(NOT applied EQUAL 0)
                message(FATAL_ERROR "[vAi] EVA patch ${name} failed to apply:\n${why}")
            endif()
            message(STATUS "[vAi] EVA patch applied: ${name}")
            continue()
        endif()
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${patch}"
                        WORKING_DIRECTORY "${eva_dir}" RESULT_VARIABLE is_in OUTPUT_QUIET ERROR_QUIET)
        if(is_in EQUAL 0)
            message(STATUS "[vAi] EVA patch already applied: ${name}")
        else()
            message(FATAL_ERROR "[vAi] EVA patch ${name} neither applies nor is already applied to ${eva_dir}:\n${why}"
                                "Reset the submodule (git -C external/eva checkout -- .) and configure again, "
                                "or refresh the patch for the EVA commit in use.")
        endif()
    endforeach()
endfunction()
