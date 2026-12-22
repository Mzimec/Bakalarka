#include "../model/exact_inference_input.hpp"

#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

using cards::detail::ExactInferenceInput;

static void require(bool condition) {
    if (!condition) throw std::runtime_error("Exact inference input regression");
}

static std::vector<std::uint8_t> capture(const std::vector<double>& values,
                                       const std::vector<std::int64_t>& column) {
    std::vector<std::uint8_t> result;
    ExactInferenceInput writer;
    writer.capture(result);
    writer.add(17); writer.u16(65535); writer.i32(-2147483647);
    writer.doubles(values); writer.column(column); writer.add(29);
    require(writer.complete());
    return {writer.captured().begin(),writer.captured().end()};
}

static bool matches(std::span<const std::uint8_t> snapshot, const std::vector<double>& values,
                    const std::vector<std::int64_t>& column) {
    ExactInferenceInput reader;
    reader.compare(snapshot);
    reader.add(17); reader.u16(65535); reader.i32(-2147483647);
    reader.doubles(values); reader.column(column); reader.add(29);
    return reader.complete();
}

int main() {
    try {
        std::mt19937_64 random(49);
        for (const auto size : {0,1,31,63,64,65,127,128,129,257}) {
            std::vector<double> values(size);
            std::vector<std::int64_t> column(size,-1);
            for (int variant=0; variant<4; ++variant) {
                for (int i=0;i<size;++i) {
                    values[i]=std::bit_cast<double>(random()%4 ? std::uint64_t{0} : random());
                    column[i]=variant==0 ? -1 : variant==1 ? i%7 : variant==2 ? std::int64_t{1}<<40 : random();
                }
                const auto snapshot=capture(values,column);
                require(matches(snapshot,values,column));
                for (int i=0;i<size;++i) {
                    const auto bits=std::bit_cast<std::uint64_t>(values[i]);
                    values[i]=std::bit_cast<double>(bits^std::uint64_t{1});
                    require(!matches(snapshot,values,column));
                    values[i]=std::bit_cast<double>(bits);
                    column[i]^=std::int64_t{1}<<40;
                    require(!matches(snapshot,values,column));
                    column[i]^=std::int64_t{1}<<40;
                }
                for (std::size_t end=0;end<snapshot.size();++end)
                    require(!matches(std::span(snapshot).first(end),values,column));
                auto trailing=snapshot; trailing.push_back(0);
                require(!matches(trailing,values,column));
                values.push_back(0.);
                require(!matches(snapshot,values,column));
                values.pop_back();
            }
        }
        // Signed zero, NaN payloads, and full-width references must stay distinct.
        std::vector<double> values{0.,-0.,std::bit_cast<double>(std::uint64_t{0x7ff8000000000049})};
        std::vector<std::int64_t> column{-1,0,1};
        const auto snapshot=capture(values,column);
        values[1]=0.; require(!matches(snapshot,values,column)); values[1]=-0.;
        values[2]=std::bit_cast<double>(std::uint64_t{0x7ff800000000004a});
        require(!matches(snapshot,values,column));
        // Sparse zeros and constant reference columns should not retain dense storage.
        require(capture(std::vector<double>(1024),std::vector<std::int64_t>(1024,-1)).size()<256);
        // A reused capture buffer may be larger than the current logical input.
        // Neither old contents nor unused capacity may enter a retained entry.
        std::vector<std::uint8_t> scratch;
        ExactInferenceInput writer;
        for (auto count : {3,2000,1,128,0}) {
            std::vector<double> current(count,0.5);
            writer.capture(scratch); writer.doubles(current);
            ExactInferenceInput reader;
            reader.compare(writer.captured()); reader.doubles(current);
            require(reader.complete());
            reader.compare(scratch); reader.doubles(current);
            require(reader.complete()==(scratch.size()==writer.captured().size()));
        }
        std::cout << "Exact compact input comparisons passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
