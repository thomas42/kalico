// Second Order sections Filter implementation using Fixed Point math
//
// Copyright (C) 2025  Gareth Farrington <gareth@waves.ky>
// Tap offset/scaling adapted from Klipper commit 57330fa.
//
// This file may be distributed under the terms of the GNU GPLv3 license.

#include "basecmd.h" // oid_alloc
#include "autoconf.h" // CONFIG_WANT_TRIGGER_ANALOG
#include "command.h" // DECL_COMMAND
#include "sched.h" // shutdown
#include "sos_filter.h" // sos_filter

typedef int32_t fixedQ_coeff_t;
typedef int32_t fixedQ_value_t;

// filter strucutre sizes
#define SECTION_WIDTH 5
#define STATE_WIDTH 2

struct sos_filter_section {
    // filter composed of second order sections
    fixedQ_coeff_t coeff[SECTION_WIDTH]; // aka sos
    fixedQ_value_t state[STATE_WIDTH];   // aka zi
};

struct sos_filter {
    uint8_t max_sections, n_sections, coeff_frac_bits, is_active;
    uint8_t auto_offset, scale_frac_bits;
    int32_t offset, scale;
    // filter composed of second order sections
    struct sos_filter_section filter[0];
};

static inline uint8_t
overflows_int32(int64_t value) {
    return value > (int64_t)INT32_MAX || value < (int64_t)INT32_MIN;
}

// Multiply a coefficient in fixedQ_coeff_t by a value fixedQ_value_t
static int64_t
fixed_mul(fixedQ_coeff_t coeff, fixedQ_value_t value, uint8_t frac_bits)
{
    int64_t product = (int64_t)coeff * (int64_t)value;
    if (frac_bits)
        product += 1LL << (frac_bits - 1);
    return product >> frac_bits;
}

// Apply the sosfilt algorithm to a new datapoint
static int
filter_sections(struct sos_filter *sf, int32_t *pvalue)
{
    uint8_t frac_bits = sf->coeff_frac_bits;
    int32_t cur_val = *pvalue;
    for (int section_idx = 0; section_idx < sf->n_sections; section_idx++) {
        struct sos_filter_section *section = &sf->filter[section_idx];
        int32_t *c = section->coeff;
        int64_t c0 = fixed_mul(c[0], cur_val, frac_bits);
        int64_t next_val = c0 + section->state[0];
        if (overflows_int32(c0) || overflows_int32(next_val))
            return -1;
        int64_t c1 = fixed_mul(c[1], cur_val, frac_bits);
        int64_t c2 = fixed_mul(c[2], cur_val, frac_bits);
        int64_t c3 = fixed_mul(c[3], next_val, frac_bits);
        int64_t c4 = fixed_mul(c[4], next_val, frac_bits);
        int64_t state0 = c1 - c3 + section->state[1], state1 = c2 - c4;
        if (overflows_int32(c1) || overflows_int32(c2)
            || overflows_int32(c3) || overflows_int32(c4)
            || overflows_int32(state0) || overflows_int32(state1))
            return -1;
        section->state[0] = state0;
        section->state[1] = state1;
        cur_val = next_val;
    }
    *pvalue = cur_val;
    return 0;
}

int32_t
sosfilt(struct sos_filter *sf, int32_t value)
{
    if (!sf->is_active)
        shutdown("sos_filter not property initialized");
    if (filter_sections(sf, &value))
        shutdown("fixed_mul: overflow");
    return value;
}

#if CONFIG_WANT_TRIGGER_ANALOG
int
sos_filter_apply(struct sos_filter *sf, int32_t *pvalue)
{
    if (!sf->is_active)
        return -1;
    if (sf->auto_offset) {
        if (*pvalue == INT32_MIN)
            return -1;
        sf->offset = -*pvalue;
        sf->auto_offset = 0;
    }
    int64_t offset_value = (int64_t)*pvalue + sf->offset;
    if (overflows_int32(offset_value))
        return -1;
    int64_t value = fixed_mul(sf->scale, offset_value, sf->scale_frac_bits);
    if (overflows_int32(value))
        return -1;
    *pvalue = value;
    return filter_sections(sf, pvalue);
}

void
command_sos_filter_set_offset_scale(uint32_t *args)
{
    struct sos_filter *sf = sos_filter_oid_lookup(args[0]);
    if (args[3] > 31)
        shutdown("Invalid sos filter scale fractional bits");
    sf->offset = args[1];
    sf->scale = args[2];
    sf->scale_frac_bits = args[3];
    sf->auto_offset = args[4];
}
DECL_COMMAND(command_sos_filter_set_offset_scale,
    "sos_filter_set_offset_scale oid=%c offset=%i scale=%i scale_frac_bits=%c"
    " auto_offset=%c");
#endif

// Create an sos_filter
void
command_config_sos_filter(uint32_t *args)
{
    uint8_t max_sections = args[1];
    uint32_t size = offsetof(struct sos_filter, filter[max_sections]);
    struct sos_filter *sf = oid_alloc(args[0]
                            , command_config_sos_filter, size);
    sf->max_sections = max_sections;
    sf->is_active = 0;
    sf->scale = 1;
}
DECL_COMMAND(command_config_sos_filter, "config_sos_filter oid=%c"
    " max_sections=%c");

// Lookup an sos_filter
struct sos_filter *
sos_filter_oid_lookup(uint8_t oid)
{
    return oid_lookup(oid, command_config_sos_filter);
}

// Check that a section index parameter is valid
static void
validate_section_index(struct sos_filter *sf, uint8_t section_idx)
{
    if (section_idx >= sf->max_sections)
        shutdown("Filter section index larger than max_sections");
}

// Set one section of the filter
void
command_sos_filter_set_section(uint32_t *args)
{
    struct sos_filter *sf = sos_filter_oid_lookup(args[0]);
    // setting a section marks the filter as inactive
    sf->is_active = 0;
    uint8_t section_idx = args[1];
    validate_section_index(sf, section_idx);
    // copy section data
    const uint8_t arg_base = 2;
    for (uint8_t i = 0; i < SECTION_WIDTH; i++) {
        sf->filter[section_idx].coeff[i] = args[i + arg_base];
    }
}
DECL_COMMAND(command_sos_filter_set_section
    , "sos_filter_set_section oid=%c section_idx=%c"
    " sos0=%i sos1=%i sos2=%i sos3=%i sos4=%i");

// Set the state of one section of the filter
void
command_sos_filter_set_state(uint32_t *args)
{
    struct sos_filter *sf = sos_filter_oid_lookup(args[0]);
    // setting a section's state marks the filter as inactive
    sf->is_active = 0;
    // copy state data
    uint8_t section_idx = args[1];
    validate_section_index(sf, section_idx);
    const uint8_t arg_base = 2;
    sf->filter[section_idx].state[0] = args[0 + arg_base];
    sf->filter[section_idx].state[1] = args[1 + arg_base];
}
DECL_COMMAND(command_sos_filter_set_state
    , "sos_filter_set_state oid=%c section_idx=%c state0=%i state1=%i");

// Set one section of the filter
void
command_sos_filter_activate(uint32_t *args)
{
    struct sos_filter *sf = sos_filter_oid_lookup(args[0]);
    uint8_t n_sections = args[1];
    if (n_sections > sf->max_sections)
        shutdown("Filter section index larger than max_sections");
    sf->n_sections = n_sections;
    const uint8_t coeff_int_bits = args[2];
    if (coeff_int_bits > 31)
        shutdown("Invalid sos filter coefficient integer bits");
    sf->coeff_frac_bits = (31 - coeff_int_bits);
    // mark filter as ready to use
    sf->is_active = 1;
}
DECL_COMMAND(command_sos_filter_activate
    , "sos_filter_set_active oid=%c n_sections=%c coeff_int_bits=%c");
