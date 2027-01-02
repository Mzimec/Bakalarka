#include "../rules/typed_result_frame.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace cards::r1::results;

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(#__VA_ARGS__); } while (false)

constexpr Layout example = [] {
    Layout layout{};
    layout.slots[0] = {Kind::integer, 0, 0};
    layout.slots[2] = {Kind::boolean, 1, 0};
    layout.slots[4] = {Kind::player, 2, 0};
    layout.slots[7] = {Kind::object, 3, 0};
    layout.slots[target_collection_slot] = {Kind::collection, 4, 3};
    return layout;
}();

constexpr Mask capture_mask = slot_bit(0) | slot_bit(7) | slot_bit(target_collection_slot);
constexpr SuspensionSite site{capture_mask, 2};

static_assert(example.valid_for(8));
static_assert(!example.valid_for(7));
static_assert(example.words() == 8);
static_assert(site.valid_for(example));
static_assert(!SuspensionSite{capture_mask | slot_bit(2), 2}.valid_for(example));
static_assert(Frame<8>::payload_bytes == 64);
static_assert(std::is_trivially_copyable_v<Frame<8>::Image>);

void layout_checks() {
    auto invalid = example;
    invalid.slots[2].offset = 0;
    CHECK(!invalid.valid_for(8));
    invalid = example;
    invalid.slots[2].capacity = 1;
    CHECK(!invalid.valid_for(8));
    invalid = example;
    invalid.slots[target_collection_slot].kind = Kind::object;
    invalid.slots[target_collection_slot].capacity = 0;
    CHECK(!invalid.valid_for(8));
    invalid = example;
    invalid.slots[target_collection_slot].capacity = 0;
    CHECK(!invalid.valid_for(8));
    invalid = example;
    invalid.slots[1] = {Kind::unused, 4, 0};
    CHECK(!invalid.valid_for(8));
    invalid = example;
    invalid.slots[0].kind = static_cast<Kind>(255);
    CHECK(!invalid.valid_for(8));
    bool threw = false;
    try {
        Frame<8> frame(invalid);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    constexpr Layout empty{};
    Frame<0> empty_frame(empty);
    CHECK(empty_frame.capture(0).has_value());
    CHECK(!empty_frame.capture(slot_bit(0)));
}

void typed_values_and_capture() {
    Frame<8> frame(example);
    const ObjectHandle first{12, 9}, second{3, 42};
    const std::array members{first, second};
    CHECK(!frame.integer(0));
    CHECK(!frame.store_integer(2, 1));
    CHECK(!frame.store_integer(0, integer_limit + 1));
    CHECK(!frame.store_integer(0, std::numeric_limits<std::int64_t>::min()));
    CHECK(frame.store_integer(0, -17));
    CHECK(frame.integer(0) == -17);
    CHECK(!frame.object(0));
    CHECK(frame.store_boolean(2, false));
    CHECK(frame.boolean(2).has_value());
    CHECK(frame.boolean(2) == false);
    CHECK(frame.store_player(4, PlayerId{123}));
    CHECK(frame.player(4) == PlayerId{123});
    CHECK(!frame.store_player(4, PlayerId{ObjectHandle::null_index}));
    CHECK(frame.store_object(7, ObjectHandle{}));
    CHECK(frame.object(7)->is_null()); // Null is a value, distinct from uninitialized.
    CHECK(!frame.store_object(7, ObjectHandle{ObjectHandle::null_index, 1}));
    CHECK(frame.store_object(7, first));
    CHECK(frame.object(7) == first);
    CHECK(frame.store_collection(target_collection_slot, members));
    CHECK(frame.collection(target_collection_slot)->size == 2);
    CHECK(frame.collection(target_collection_slot)->members[1] == second);
    CHECK(!frame.store_collection(target_collection_slot, std::array{first, first}));
    CHECK(!frame.store_collection(target_collection_slot, std::array{first, ObjectHandle{}}));
    CHECK(!frame.store_collection(target_collection_slot, std::array{first, second, ObjectHandle{1, 2}, ObjectHandle{2, 3}}));
    CHECK(frame.collection(target_collection_slot)->members[1] == second);

    const auto snapshot = frame.capture(site);
    CHECK(snapshot.has_value());
    CHECK(snapshot->initialized == capture_mask);
    CHECK(snapshot->words[1] == 0 && snapshot->words[2] == 0 && snapshot->words[7] == 0);
    CHECK(!frame.capture(capture_mask | slot_bit(1)));
    CHECK(!frame.capture(capture_mask | (Mask{1} << 63)));
    CHECK(!frame.capture(SuspensionSite{capture_mask | slot_bit(2), 2}));

    Frame<8> resumed(example);
    CHECK(resumed.restore(*snapshot, site));
    CHECK(resumed.integer(0) == -17 && resumed.object(7) == first);
    CHECK(!resumed.boolean(2) && !resumed.player(4));
    CHECK(resumed.collection(target_collection_slot)->members[1] == second);
    CHECK(resumed.store_boolean(2, true)); // A fresh decision result.
    CHECK(resumed.boolean(2) == true);
    CHECK(resumed.clear(target_collection_slot));
    CHECK(!resumed.collection(target_collection_slot));
    CHECK(resumed.store_collection(target_collection_slot, {}));
    CHECK(resumed.collection(target_collection_slot)->size == 0);
    CHECK(resumed.capture(slot_bit(target_collection_slot))->words[4] == 0);
    CHECK(resumed.store_collection(target_collection_slot,
        std::array{first, second, ObjectHandle{1, 2}}));
    CHECK(resumed.collection(target_collection_slot)->size == 3);
    CHECK(resumed.store_collection(target_collection_slot, std::array{second}));
    const auto shrunk = resumed.capture(slot_bit(target_collection_slot));
    CHECK(shrunk->words[6] == 0 && shrunk->words[7] == 0);
}

void invalid_images_are_atomic() {
    Frame<8> frame(example);
    CHECK(frame.store_integer(0, 3));
    CHECK(frame.store_object(7, ObjectHandle{5, 6}));
    CHECK(frame.store_collection(target_collection_slot, std::array{ObjectHandle{5, 6}}));
    const auto original = *frame.capture(capture_mask);
    auto reject = [&](Frame<8>::Image corrupt) {
        CHECK(!frame.restore(corrupt, capture_mask));
        CHECK(frame.capture(capture_mask) == original);
    };
    auto corrupt = original;
    corrupt.initialized ^= slot_bit(0);
    reject(corrupt);
    corrupt = original;
    corrupt.layout_fingerprint ^= 1;
    reject(corrupt);
    corrupt = original;
    corrupt.words[0] = 2 * integer_limit + 1;
    reject(corrupt);
    corrupt = original;
    corrupt.words[1] = 1; // Dead storage must be canonical.
    reject(corrupt);
    corrupt = original;
    corrupt.words[3] = ObjectHandle{ObjectHandle::null_index, 1}.encode();
    reject(corrupt);
    corrupt = original;
    corrupt.words[4] = 4;
    reject(corrupt);
    corrupt = original;
    corrupt.words[6] = 7; // Collection tail must be zero.
    reject(corrupt);
    corrupt = original;
    corrupt.words[4] = 2;
    corrupt.words[6] = corrupt.words[5]; // Duplicated member.
    reject(corrupt);
    CHECK(!frame.restore(original, slot_bit(0)));

    auto other_layout = example;
    other_layout.slots[0].kind = Kind::player; // Same offsets, different schema.
    Frame<8> other(other_layout);
    CHECK(!other.restore(original, capture_mask));
    Frame<9> padded(example);
    CHECK(padded.store_integer(0, 2));
    auto padded_snapshot = *padded.capture(slot_bit(0));
    padded_snapshot.words[8] = 1;
    CHECK(!padded.restore(padded_snapshot, slot_bit(0)));
    CHECK(frame.store_boolean(2, false));
    CHECK(frame.store_player(4, {3}));
    const auto scalar_mask = slot_bit(2) | slot_bit(4);
    const auto scalar_snapshot = *frame.capture(scalar_mask);
    auto malformed = scalar_snapshot;
    malformed.words[1] = 2;
    CHECK(!frame.restore(malformed, scalar_mask));
    malformed = scalar_snapshot;
    malformed.words[2] = ObjectHandle::null_index;
    CHECK(!frame.restore(malformed, scalar_mask));
}

void owned_layout_and_lexical_collection() {
    Layout layout{};
    layout.slots[5] = {Kind::collection, 0, 2};
    layout.slots[7] = {Kind::object, 3, 0};
    Frame<4> frame(layout);
    // The executing descriptor is owned and remains valid after caller mutation.
    layout.slots[5].offset = 200;
    CHECK(frame.store_collection(5, std::array{ObjectHandle{1, 1}, ObjectHandle{1, 2}}));
    CHECK(frame.store_object(7, {1, 2}));
    const auto snapshot = frame.capture(slot_bit(5) | slot_bit(7));
    CHECK(snapshot.has_value());
    CHECK(frame.collection(5)->size == 2);
    CHECK(frame.collection(5)->members[0].generation == 1);
    CHECK(frame.collection(5)->members[1].generation == 2);
}

int main() {
    try {
        layout_checks();
        typed_values_and_capture();
        invalid_images_are_atomic();
        owned_layout_and_lexical_collection();
        std::cout << "typed result frame: 4 test groups passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "typed result frame: " << e.what() << '\n';
        return 1;
    }
}
