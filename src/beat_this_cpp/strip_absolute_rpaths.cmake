# Install script (see install.cmake): removes the absolute rpaths of beat_this_installed_library,
# keeping the relative ones ($ORIGIN..., @loader_path...).
if(APPLE)
    execute_process(COMMAND otool -l "${beat_this_installed_library}"
            OUTPUT_VARIABLE load_commands COMMAND_ERROR_IS_FATAL ANY)
    # "cmd LC_RPATH\n cmdsize N\n path <path> (offset M)"
    string(REGEX MATCHALL "LC_RPATH\n[^\n]*\n +path [^\n]*" entries "${load_commands}")
    foreach(entry IN LISTS entries)
        string(REGEX REPLACE ".*path (.*) \\(offset [0-9]+\\)$" "\\1" path "${entry}")
        if(IS_ABSOLUTE "${path}")
            message(STATUS "Removing rpath ${path}")
            execute_process(COMMAND install_name_tool -delete_rpath "${path}" "${beat_this_installed_library}"
                    COMMAND_ERROR_IS_FATAL ANY)
        endif()
    endforeach()
else()
    # " 0x000000000000001d (RUNPATH)  Library runpath: [$ORIGIN:$ORIGIN/../lib:/abs/path]"
    execute_process(COMMAND readelf -d "${beat_this_installed_library}"
            OUTPUT_VARIABLE dynamic_section COMMAND_ERROR_IS_FATAL ANY)
    if(dynamic_section MATCHES "\\((RUNPATH|RPATH)\\)[^\n]*\\[([^]\n]*)\\]")
        string(REPLACE ":" ";" paths "${CMAKE_MATCH_2}")
        set(kept)
        foreach(path IN LISTS paths)
            if(IS_ABSOLUTE "${path}")
                message(STATUS "Removing rpath ${path}")
            else()
                list(APPEND kept "${path}")
            endif()
        endforeach()
        list(JOIN kept ":" new_rpath)
        file(RPATH_SET FILE "${beat_this_installed_library}" NEW_RPATH "${new_rpath}")
    endif()
endif()
