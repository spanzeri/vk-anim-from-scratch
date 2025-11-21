// filepath: tests/json_parser_test.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

#define main        __dont_use_normal_main__
#include "../src/main.c"
#undef main

/* Helper to map token kind to string (keeps output readable). */
static const char* json_token_kind_name(int k) {
    switch ((int)k) {
        case JSON_TOK_INVALID: return "INVALID";
        case JSON_TOK_OBJECT:  return "OBJECT";
        case JSON_TOK_ARRAY:   return "ARRAY";
        case JSON_TOK_STRING:  return "STRING";
        case JSON_TOK_INTEGER: return "INTEGER";
        case JSON_TOK_FLOAT:   return "FLOAT";
        case JSON_TOK_TRUE:    return "TRUE";
        case JSON_TOK_FALSE:   return "FALSE";
        case JSON_TOK_NULL:    return "NULL";
        default: return "??";
    }
}

/* Print a token's substring (not null-terminated in buffer). */
static void print_substr(const char *start, const char *end) {
    size_t len = (size_t)(end - start);
    putchar('"');
    for (size_t i = 0; i < len; ++i) {
        char c = start[i];
        /* Print control characters as escapes for readability */
        if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else putchar(c);
    }
    putchar('"');
}

/* Single test runner for one JSON string. */
static bool run_one(const char *json, const char *name, int expected_val)
{
    printf("=== Test: %s ===\n", name);
    size_t size = strlen(json);

    JSON_Parser p = json_parser_init(json, size);

    /* First pass: count tokens (pass toks=NULL, tok_count=0) */
    int needed = json_parse(&p, NULL, 0);
    if (needed != expected_val) {
        printf("FAIL: Expected %d tokens, but first pass returned %d\n\n", expected_val, needed);
    }
    if (needed < 0) {
        printf("First pass returned error: %d\n\n", needed);
        return needed == expected_val;
    }
    printf("Tokens needed: %d\n", needed);
    if (needed == 0) {
        printf("(no tokens)\n\n");
        return true;
    }

    JSON_Token *toks = (JSON_Token*)malloc(sizeof(JSON_Token) * (size_t)needed);
    if (!toks) {
        perror("malloc");
        exit(1);
    }
    /* Clear tokens to make output deterministic */
    memset(toks, 0, sizeof(JSON_Token) * (size_t)needed);

    /* Second pass: actually fill tokens */
    p = json_parser_init(json, size);
    int parsed = json_parse(&p, toks, needed);
    if (parsed != needed && parsed >= 0) {
        printf("FAIL: second pass returned %d tokens, expected %d\n", parsed, needed);
    }
    if (parsed < 0) {
        printf("Second pass returned error: %d\n\n", parsed);
        free(toks);
        return false;
    }

    /* Print tokens */
    for (int i = 0; i < parsed; ++i) {
        JSON_Token *t = &toks[i];
        int parent_index = -1;
        if (t->parent) {
            parent_index = (int)(t->parent - toks); /* pointer difference to find index */
            if (parent_index < 0 || parent_index >= parsed) parent_index = -2; /* out-of-range marker */
        }
        printf("tok[%3d] kind=%-8s size=%3d parent=%3d ", i, json_token_kind_name(t->kind), t->size, parent_index);
        if (t->start && t->end && t->end >= t->start) {
            print_substr(t->start, t->end);
        } else {
            printf("(no text)");
        }
        printf("\n");
    }

    printf("\n");
    free(toks);
    return true;
}

int main(void)
{
    /* A selection of JSON inputs to validate common and edge cases. */
    const struct { const char *s; const char *name; int expected_val; } tests[] = {
        { "{}", "Empty object", 1 },
        { "[]", "Empty array (root)", 1 },
        { "{\"a\": 1, \"b\": [true, false, null]}", "Object with array and literals", 8 },
        { "[ {\"x\": -12.34e+2}, 42 ]", "Array with object and numbers", 5 },
        { "\"just a string\"", "Top-level string (allowed?)", 1 },
        { " { \"escaped\": \"line\\nbreak\", \"u\": \"\\u0041\" } ", "Escapes and unicode-escape", 5 },
        { "{\"nested\": {\"inner\": [1, 2, 3]}}", "Nested objects and arrays", 8 },
        { "{\"empty_array\": [], \"empty_object\": {}}", "Empty array and object as values", 5 },
        { "{\"mixed\": [123, \"text\", true, null, {\"k\": \"v\"}]}", "Mixed array contents", 10 },
        { "{", "Error: missing closing brace", -2 },
        { "[1, 2, 3", "Error: missing closing bracket", -3 },
        { "{\"k\":}", "Error: missing value after colon", -5 },
        { "{\"incomplete\": \"test", "Error: unterminated string", -6 },
        { "12345", "Top-level integer", 1 },
        { "-0.5e-2", "Top-level float (negative exponent)", 1 },
    };

    size_t ntests = sizeof(tests) / sizeof(tests[0]);
    bool all_passed = true;
    for (size_t i = 0; i < ntests; ++i) {
       all_passed &= run_one(tests[i].s, tests[i].name, tests[i].expected_val);
    }

    return all_passed ? 0 : 1;
}
