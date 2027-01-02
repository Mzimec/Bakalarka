#pragma once

// Experimental, game-independent continuation storage. Layouts are immutable;
// frame images contain only bounded values, never host pointers or live objects.
// No dependency on the installed VM, position image, or catalog ABI.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

namespace cards::r1::results {

inline constexpr std::size_t lexical_slots = 32;
inline constexpr std::size_t target_collection_slot = lexical_slots;
inline constexpr std::size_t slot_count = lexical_slots + 1;
inline constexpr std::size_t max_collection_size = 32;
inline constexpr std::size_t max_words = 128;
inline constexpr std::int64_t integer_limit = 1'000'000;
using Word = std::uint64_t;
using Mask = std::uint64_t;

constexpr Mask slot_bit(std::size_t slot) noexcept {
    return slot < slot_count ? Mask{1} << slot : Mask{0};
}

enum class Kind : std::uint8_t { unused, integer, boolean, player, object, collection };

struct SlotSpec {
    Kind kind = Kind::unused;
    std::uint16_t offset = 0;
    std::uint8_t capacity = 0; // Collection members only; one additional word is its length.

    constexpr std::size_t width() const noexcept {
        switch (kind) {
        case Kind::unused: return 0;
        case Kind::collection: return static_cast<std::size_t>(capacity) + 1;
        case Kind::integer: case Kind::boolean: case Kind::player: case Kind::object: return 1;
        }
        return 0;
    }
};

struct Layout {
    std::array<SlotSpec, slot_count> slots{};

    constexpr std::size_t words() const noexcept {
        std::size_t count = 0;
        for (auto s : slots) count += s.width();
        return count;
    }

    constexpr Mask occupied() const noexcept {
        Mask mask = 0;
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (slots[i].kind != Kind::unused) mask |= slot_bit(i);
        return mask;
    }

    // One deterministic packed layout: no overlap, gaps, ambiguous capacity, or
    // implicit fallback storage. The final logical slot is an external collection.
    constexpr bool valid_for(std::size_t word_capacity) const noexcept {
        if (word_capacity > max_words) return false;
        std::size_t offset = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto s = slots[i];
            if (s.kind == Kind::unused) {
                if (s.offset || s.capacity) return false;
                continue;
            }
            if (!s.width() || s.offset != offset) return false;
            if (i == target_collection_slot && s.kind != Kind::collection) return false;
            if (s.kind == Kind::collection) {
                if (!s.capacity || s.capacity > max_collection_size) return false;
            } else if (s.capacity) return false;
            offset += s.width();
            if (offset > word_capacity) return false;
        }
        return true;
    }

    // Format-tagged schema fingerprint, not a cryptographic authenticator or a
    // program identity. The caller must still associate a snapshot with its program/site.
    constexpr Word fingerprint() const noexcept {
        Word h = 14695981039346656037ull;
        const auto append = [&h](Word value) constexpr {
            h = (h ^ value) * 1099511628211ull;
        };
        append(1); // Format version.
        for (auto s : slots) {
            append(static_cast<Word>(s.kind));
            append(s.offset);
            append(s.capacity);
        }
        return h;
    }
};

struct SuspensionSite {
    Mask live_mask = 0;
    int result_slot = -1; // Assigned by the resumer, not captured before suspension.
    constexpr bool valid_for(const Layout& layout) const noexcept {
        if (live_mask & ~layout.occupied()) return false;
        if (result_slot == -1) return true;
        if (result_slot < 0 || static_cast<std::size_t>(result_slot) >= lexical_slots) return false;
        return layout.slots[static_cast<std::size_t>(result_slot)].kind == Kind::boolean
            && !(live_mask & slot_bit(static_cast<std::size_t>(result_slot)));
    }
};

struct ObjectHandle {
    static constexpr std::uint32_t null_index = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t index = null_index;
    std::uint32_t generation = 0;

    constexpr bool is_null() const noexcept { return index == null_index; }
    constexpr bool well_formed() const noexcept { return !is_null() || generation == 0; }
    constexpr Word encode() const noexcept {
        return (static_cast<Word>(generation) << 32) | index;
    }
    static constexpr ObjectHandle decode(Word word) noexcept {
        return {static_cast<std::uint32_t>(word), static_cast<std::uint32_t>(word >> 32)};
    }
    constexpr bool operator==(const ObjectHandle&) const = default;
};

struct PlayerId {
    std::uint32_t value = 0;
    constexpr bool well_formed() const noexcept { return value != ObjectHandle::null_index; }
    constexpr bool operator==(const PlayerId&) const = default;
};

struct CollectionSnapshot {
    std::array<ObjectHandle, max_collection_size> members{};
    std::size_t size = 0;

    constexpr std::span<const ObjectHandle> view() const noexcept {
        return {members.data(), std::min(size, members.size())};
    }
};

template<std::size_t WordCapacity>
struct FrameImage {
    Word layout_fingerprint = 0;
    Mask initialized = 0;
    std::array<Word, WordCapacity> words{};
    constexpr bool operator==(const FrameImage&) const = default;
};

template<std::size_t WordCapacity>
class Frame {
    static_assert(WordCapacity <= max_words);
    const Layout layout_; // Owned descriptor; caller mutation cannot invalidate offsets.
    FrameImage<WordCapacity> image_{};

    constexpr const SlotSpec* spec(std::size_t slot, Kind expected) const noexcept {
        return slot < slot_count && layout_.slots[slot].kind == expected
            ? &layout_.slots[slot] : nullptr;
    }
    constexpr const SlotSpec* readable(std::size_t slot, Kind expected) const noexcept {
        return initialized(slot) ? spec(slot, expected) : nullptr;
    }
    constexpr bool write(std::size_t slot, Kind kind, Word value) noexcept {
        const auto* s = spec(slot, kind);
        if (!s) return false;
        image_.words[s->offset] = value;
        image_.initialized |= slot_bit(slot);
        return true;
    }
    constexpr std::optional<Word> read(std::size_t slot, Kind kind) const noexcept {
        const auto* s = readable(slot, kind);
        return s ? std::optional<Word>{image_.words[s->offset]} : std::nullopt;
    }
    static constexpr bool unique_member(ObjectHandle h, std::span<const ObjectHandle> previous) noexcept {
        if (!h.well_formed() || h.is_null()) return false;
        for (auto other : previous) if (other == h) return false;
        return true;
    }
    constexpr bool valid_image(const FrameImage<WordCapacity>& image, Mask expected) const noexcept {
        if (image.layout_fingerprint != image_.layout_fingerprint || image.initialized != expected
                || (expected & ~layout_.occupied())) return false;
        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            const auto s = layout_.slots[slot];
            if (s.kind == Kind::unused) continue;
            const auto offset = static_cast<std::size_t>(s.offset);
            if (!(expected & slot_bit(slot))) {
                for (std::size_t j = 0; j < s.width(); ++j)
                    if (image.words[offset + j]) return false;
                continue;
            }
            const auto word = image.words[offset];
            switch (s.kind) {
            case Kind::integer:
                if (word > static_cast<Word>(2 * integer_limit)) return false;
                break;
            case Kind::boolean:
                if (word > 1) return false;
                break;
            case Kind::player:
                if (word >= ObjectHandle::null_index) return false;
                break;
            case Kind::object:
                if (!ObjectHandle::decode(word).well_formed()) return false;
                break;
            case Kind::collection: {
                if (word > s.capacity) return false;
                CollectionSnapshot checked;
                for (std::size_t j = 0; j < s.capacity; ++j) {
                    const auto member = image.words[offset + 1 + j];
                    if (j >= word) {
                        if (member) return false;
                    } else {
                        auto h = ObjectHandle::decode(member);
                        if (!unique_member(h, checked.view())) return false;
                        checked.members[checked.size++] = h;
                    }
                }
                break;
            }
            case Kind::unused: break;
            }
        }
        for (std::size_t j = layout_.words(); j < WordCapacity; ++j)
            if (image.words[j]) return false;
        return true;
    }

public:
    using Image = FrameImage<WordCapacity>;

    explicit constexpr Frame(const Layout& layout) : layout_(layout) {
        if (!layout_.valid_for(WordCapacity)) throw std::invalid_argument("invalid typed result layout");
        image_.layout_fingerprint = layout_.fingerprint();
    }

    static constexpr std::size_t payload_bytes = WordCapacity * sizeof(Word);
    constexpr const Layout& layout() const noexcept { return layout_; }
    constexpr bool initialized(std::size_t slot) const noexcept {
        return (image_.initialized & slot_bit(slot)) != 0;
    }

    constexpr bool clear(std::size_t slot) noexcept {
        if (slot >= slot_count || layout_.slots[slot].kind == Kind::unused) return false;
        auto s = layout_.slots[slot];
        for (std::size_t j = 0; j < s.width(); ++j) image_.words[s.offset + j] = 0;
        image_.initialized &= ~slot_bit(slot);
        return true;
    }

    constexpr bool store_integer(std::size_t slot, std::int64_t value) noexcept {
        return value >= -integer_limit && value <= integer_limit
            && write(slot, Kind::integer, static_cast<Word>(value + integer_limit));
    }
    constexpr std::optional<std::int64_t> integer(std::size_t slot) const noexcept {
        const auto value = read(slot, Kind::integer);
        return value ? std::optional<std::int64_t>{static_cast<std::int64_t>(*value) - integer_limit} : std::nullopt;
    }
    constexpr bool store_boolean(std::size_t slot, bool value) noexcept {
        return write(slot, Kind::boolean, value ? 1 : 0);
    }
    constexpr std::optional<bool> boolean(std::size_t slot) const noexcept {
        const auto value = read(slot, Kind::boolean);
        return value ? std::optional<bool>{*value != 0} : std::nullopt;
    }
    constexpr bool store_player(std::size_t slot, PlayerId value) noexcept {
        return value.well_formed() && write(slot, Kind::player, value.value);
    }
    constexpr std::optional<PlayerId> player(std::size_t slot) const noexcept {
        const auto value = read(slot, Kind::player);
        return value ? std::optional<PlayerId>{PlayerId{static_cast<std::uint32_t>(*value)}} : std::nullopt;
    }
    constexpr bool store_object(std::size_t slot, ObjectHandle value) noexcept {
        return value.well_formed() && write(slot, Kind::object, value.encode());
    }
    constexpr std::optional<ObjectHandle> object(std::size_t slot) const noexcept {
        const auto value = read(slot, Kind::object);
        return value ? std::optional<ObjectHandle>{ObjectHandle::decode(*value)} : std::nullopt;
    }

    // Ordered snapshot of unique non-null identities. A generation-qualified
    // identity is not proof of liveness; the host checks it again before use.
    constexpr bool store_collection(std::size_t slot, std::span<const ObjectHandle> members) noexcept {
        const auto* s = spec(slot, Kind::collection);
        if (!s || members.size() > s->capacity) return false;
        for (std::size_t i = 0; i < members.size(); ++i)
            if (!unique_member(members[i], members.first(i))) return false;
        image_.words[s->offset] = members.size();
        for (std::size_t i = 0; i < s->capacity; ++i)
            image_.words[s->offset + 1 + i] = i < members.size() ? members[i].encode() : 0;
        image_.initialized |= slot_bit(slot);
        return true;
    }
    constexpr std::optional<CollectionSnapshot> collection(std::size_t slot) const noexcept {
        const auto* s = readable(slot, Kind::collection);
        if (!s) return std::nullopt;
        CollectionSnapshot result;
        result.size = static_cast<std::size_t>(image_.words[s->offset]);
        for (std::size_t i = 0; i < result.size; ++i)
            result.members[i] = ObjectHandle::decode(image_.words[s->offset + 1 + i]);
        return result;
    }

    // Capture only the exact live slots and canonicalize everything else to
    // zero. Missing required data is an error, never a zero/default substitute.
    constexpr std::optional<Image> capture(Mask live) const noexcept {
        if (live & ~image_.initialized) return std::nullopt;
        Image snapshot{};
        snapshot.layout_fingerprint = image_.layout_fingerprint;
        snapshot.initialized = live;
        for (std::size_t i = 0; i < slot_count; ++i) {
            if (!(live & slot_bit(i))) continue;
            const auto s = layout_.slots[i];
            for (std::size_t j = 0; j < s.width(); ++j)
                snapshot.words[s.offset + j] = image_.words[s.offset + j];
        }
        return snapshot;
    }
    constexpr bool restore(const Image& snapshot, Mask expected) noexcept {
        if (!valid_image(snapshot, expected)) return false;
        image_ = snapshot;
        return true;
    }
    constexpr std::optional<Image> capture(const SuspensionSite& site) const noexcept {
        return site.valid_for(layout_) ? capture(site.live_mask) : std::nullopt;
    }
    constexpr bool restore(const Image& snapshot, const SuspensionSite& site) noexcept {
        return site.valid_for(layout_) && restore(snapshot, site.live_mask);
    }
};

} // namespace cards::r1::results
