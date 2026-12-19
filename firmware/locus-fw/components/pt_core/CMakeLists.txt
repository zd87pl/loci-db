idf_component_register(SRCS "pt_crc.c" "pt_hilbert.c" "pt_engine.c" "pt_proto.c" "pt_reflex.c" "pt_journal.c" "pt_persist.c"
                       INCLUDE_DIRS "include")
if(CONFIG_LOCUS_BENCH)
    # Cycle counters in the box scan (pt_engine.h, pt_profile_t), printed by main/bench.c.
    target_compile_definitions(${COMPONENT_LIB} PUBLIC PT_PROFILE)
endif()
if(CONFIG_LOCUS_REFINE_DIV)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PT_REFINE_DIV=${CONFIG_LOCUS_REFINE_DIV}u)
endif()
