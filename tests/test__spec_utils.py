import math
import re
import time

import pytest

from pointblank._spec_utils import (
    check_credit_card,
    check_email,
    check_iban,
    check_ipv4_address,
    check_ipv6_address,
    check_isbn,
    check_mac,
    check_phone,
    check_postal_code,
    check_swift_bic,
    check_url,
    check_vin,
    is_credit_card,
    is_isbn_10,
    is_isbn_13,
    is_vin,
    luhn,
    regex_iban,
    regex_postal_code,
    remove_hyphens,
    remove_letters,
    remove_punctuation,
    remove_spaces,
)
from pointblank.countries import COUNTRIES_WITH_FULL_DATA, LocaleGenerator


class TestRemoveHyphens:
    def test_removes_all_hyphens(self):
        assert remove_hyphens("123-456-789") == "123456789"

    def test_no_hyphens_unchanged(self):
        assert remove_hyphens("abc123") == "abc123"

    def test_replacement_string(self):
        assert remove_hyphens("123-456", replacement="_") == "123_456"

    def test_empty_string(self):
        assert remove_hyphens("") == ""


class TestRemoveSpaces:
    def test_removes_all_spaces(self):
        assert remove_spaces("hello world") == "helloworld"

    def test_no_spaces_unchanged(self):
        assert remove_spaces("nospaces") == "nospaces"

    def test_replacement_string(self):
        assert remove_spaces("a b c", replacement="-") == "a-b-c"

    def test_empty_string(self):
        assert remove_spaces("") == ""


class TestRemoveLetters:
    def test_removes_all_letters(self):
        assert remove_letters("abc123def") == "123"

    def test_no_letters_unchanged(self):
        assert remove_letters("123") == "123"

    def test_replacement_string(self):
        assert remove_letters("a1b2", replacement="_") == "_1_2"

    def test_empty_string(self):
        assert remove_letters("") == ""


class TestRemovePunctuation:
    def test_removes_punctuation(self):
        result = remove_punctuation("hello, world!")
        assert "," not in result
        assert "!" not in result

    def test_no_punctuation_unchanged(self):
        result = remove_punctuation("hello world")
        assert result == "hello world"

    def test_empty_string(self):
        assert remove_punctuation("") == ""


class TestIsIsbn10:
    def test_valid_isbn10(self):
        assert is_isbn_10("0-306-40615-2") is True

    def test_valid_isbn10_with_x_check_digit(self):
        assert is_isbn_10("0-19-853453-1") is True

    def test_invalid_isbn10(self):
        assert is_isbn_10("1234567890") is False

    def test_invalid_too_short(self):
        assert is_isbn_10("123") is False

    def test_non_numeric(self):
        assert is_isbn_10("abcdefghij") is False


class TestIsIsbn13:
    def test_valid_isbn13(self):
        assert is_isbn_13("978-0-306-40615-7") is True

    def test_invalid_isbn13(self):
        assert is_isbn_13("9780000000000") is False

    def test_invalid_too_short(self):
        assert is_isbn_13("123") is False

    def test_non_numeric(self):
        assert is_isbn_13("abcdefghijklm") is False


class TestRegexPostalCode:
    def test_us_not_in_dict_uses_fallback(self):
        pattern = regex_postal_code("US")
        assert isinstance(pattern, str)
        assert re.match(pattern, "10001")

    def test_known_country_germany(self):
        pattern = regex_postal_code("DE")
        assert re.match(pattern, "10115")
        assert not re.match(pattern, "1011")

    def test_canada(self):
        pattern = regex_postal_code("CA")
        assert re.match(pattern, "K1A0A1")

    def test_three_letter_country_code(self):
        pattern_two = regex_postal_code("DE")
        pattern_three = regex_postal_code("DEU")
        assert pattern_two == pattern_three

    def test_unknown_country_returns_fallback(self):
        pattern = regex_postal_code("XX")
        assert isinstance(pattern, str)


class TestRegexIban:
    def test_no_country_returns_generic(self):
        pattern = regex_iban()
        assert "A-Z" in pattern

    def test_known_country_gb(self):
        pattern = regex_iban("GB")
        assert "GB" in pattern

    def test_three_letter_country_aut(self):
        pattern = regex_iban("AUT")
        assert "AT" in pattern

    def test_unknown_country_returns_generic(self):
        pattern = regex_iban("ZZ")
        assert isinstance(pattern, str)
        assert "A-Z" in pattern


class TestLuhn:
    def test_valid_luhn(self):
        assert luhn("4532015112830366") is True

    def test_invalid_luhn(self):
        assert luhn("1234567890123456") is False

    def test_luhn_non_numeric_returns_false(self):
        assert luhn("453201511283036x") is False


class TestIsIsbn10Extended:
    def test_isbn10_x_check_digit(self):
        assert is_isbn_10("007462542X") is True

    def test_isbn10_invalid_format_non_digit(self):
        assert is_isbn_10("abcdefghij") is False


class TestIsIsbn13Extended:
    def test_valid_isbn13_no_hyphens(self):
        assert is_isbn_13("9780306406157") is True

    def test_isbn13_non_numeric_raises_false(self):
        assert is_isbn_13("978abc3060615") is False


class TestCheckIsbn:
    def test_valid_isbn10_in_list(self):
        assert check_isbn(["0-306-40615-2"]) == [True]

    def test_valid_isbn13_in_list(self):
        assert check_isbn(["978-0-306-40615-7"]) == [True]

    def test_none_returns_false(self):
        assert check_isbn([None]) == [False]

    def test_nan_returns_false(self):
        assert check_isbn([float("nan")]) == [False]

    def test_wrong_length_returns_false(self):
        assert check_isbn(["12345"]) == [False]

    def test_mixed_list(self):
        results = check_isbn(["0-306-40615-2", None, "12345"])
        assert results == [True, False, False]

    def test_digits_10_rejects_isbn13(self):
        assert check_isbn(["0-306-40615-2", "978-0-306-40615-7"], digits=10) == [True, False]

    @pytest.mark.parametrize("digits", [None, 13])
    def test_other_barcode_numbers_are_not_isbns(self, digits):
        # The barcode numbers (EANs) of other products have the same check digit as ISBN-13
        values = ["9780306406157", "979-10-90636-07-1", "4006381333931", "5901234123457"]
        assert check_isbn(values, digits=digits) == [True, True, False, False]

    def test_digits_13_rejects_isbn10(self):
        assert check_isbn(["0-306-40615-2", "978-0-306-40615-7"], digits=13) == [False, True]


class TestIsVin:
    def test_valid_vin(self):
        assert is_vin("1HGBH41JXMN109186") is True

    def test_invalid_vin_wrong_length(self):
        assert is_vin("1HGBH41") is False

    def test_invalid_vin_check_digit(self):
        assert is_vin("1HGBH41JXMN109187") is False


class TestCheckVin:
    def test_valid_vin_in_list(self):
        assert check_vin(["1HGBH41JXMN109186"]) == [True]

    def test_none_returns_false(self):
        assert check_vin([None]) == [False]

    def test_nan_returns_false(self):
        assert check_vin([float("nan")]) == [False]

    def test_invalid_vin_in_list(self):
        assert check_vin(["BADVIN"]) == [False]


class TestIsCreditCard:
    def test_valid_visa(self):
        assert is_credit_card("4532015112830366") is True

    def test_invalid_non_numeric(self):
        assert is_credit_card("ABCDEFGHIJKLMNOP") is False

    def test_invalid_too_short(self):
        assert is_credit_card("123456789012") is False

    def test_invalid_luhn_fails(self):
        assert is_credit_card("4532015112830360") is False


class TestCheckCreditCard:
    def test_valid_card_in_list(self):
        assert check_credit_card(["4532015112830366"]) == [True]

    def test_none_returns_false(self):
        assert check_credit_card([None]) == [False]

    def test_nan_returns_false(self):
        assert check_credit_card([float("nan")]) == [False]

    def test_invalid_in_list(self):
        assert check_credit_card(["1234567890"]) == [False]


class TestCheckIban:
    def test_valid_gb_iban(self):
        assert check_iban(["GB29NWBK60161331926819"]) == [True]

    def test_invalid_iban(self):
        assert check_iban(["NOTANIBAN"]) == [False]

    def test_wrong_check_digits(self):
        # Same as a valid IBAN with one digit changed, and with the impossible check digits "00"
        assert check_iban(["DE89370400440532013001", "DE00370400440532013000"]) == [False, False]
        assert check_iban(["DE89370400440532013001"], country="DE") == [False]

    def test_lowercase_iban(self):
        assert check_iban(["de89370400440532013000"]) == [True]

    def test_trailing_newline_is_invalid(self):
        assert check_iban(["DE89370400440532013000\n"]) == [False]
        assert check_iban(["DE89370400440532013000\n"], country="DE") == [False]

    def test_none_returns_false(self):
        assert check_iban([None]) == [False]

    def test_nan_returns_false(self):
        assert check_iban([float("nan")]) == [False]

    def test_with_country_code(self):
        result = check_iban(["GB29NWBK60161331926819"], country="GB")
        assert result == [True]


class TestCheckPostalCode:
    def test_valid_german_postal(self):
        assert check_postal_code(["10115"], country="DE") == [True]

    def test_invalid_german_postal(self):
        assert check_postal_code(["1011"], country="DE") == [False]

    def test_none_returns_false(self):
        assert check_postal_code([None], country="DE") == [False]

    def test_nan_returns_false(self):
        assert check_postal_code([float("nan")], country="DE") == [False]

    def test_liechtenstein_postal_code_is_anchored_at_both_ends(self):
        values = ["9485", "9497", "9498", "94851234", "9486-xyz", "19490", "9499"]
        expected = [True, True, True, False, False, False, False]
        assert check_postal_code(values, country="LI") == expected
        assert check_postal_code(values, country="LIE") == expected

    @pytest.mark.parametrize(
        "country, valid, leading_zero",
        [
            ("AT", "1010", "0101"),
            ("BE", "1000", "0999"),
            ("CH", "8001", "0800"),
            ("HU", "1011", "0111"),
            ("IN", "110001", "011000"),
        ],
    )
    def test_postal_codes_that_never_start_with_zero(self, country, valid, leading_zero):
        assert check_postal_code([valid, leading_zero], country=country) == [True, False]

    def test_canadian_postal_code_letters(self):
        # D, F, I, O, Q and U are never used, and W and Z never start a code
        values = ["K1A 0B1", "T2P1J9", "X0A 0H0", "D1A 0B1", "W1A 0B1", "K1D 0B1", "K1A 0U1"]
        expected = [True, True, True, False, False, False, False]
        assert check_postal_code(values, country="CA") == expected
        assert check_postal_code(values, country="CAN") == expected

    @pytest.mark.parametrize(
        "countries,valid,invalid",
        [
            (("AR", "ARG"), ["1425", "C1425", "C1425CLA"], ["142", "14255", "1425CLA"]),
            (("LU", "LUX"), ["1494", "L-1494", "L1494"], ["149", "L-14944", "LU-1494"]),
            (("PY", "PRY"), ["1209", "001518"], ["120", "12095", "0015188"]),
            (("SI", "SVN"), ["1000", "SI-1000", "SI1000"], ["100", "SI-10000", "S-1000"]),
            (("SV", "SLV"), ["1101", "CP 1101", "CP1101"], ["110", "11011", "SV 1101"]),
        ],
    )
    def test_postal_code_written_forms(self, countries, valid, invalid):
        for country in countries:
            assert check_postal_code(valid, country=country) == [True] * len(valid)
            assert check_postal_code(invalid, country=country) == [False] * len(invalid)

    @pytest.mark.parametrize(
        "countries,valid,invalid",
        [
            (("AF", "AFG"), ["100208", "1001"], ["10020", "1002081"]),
            (("AS", "ASM"), ["96799-1234", "96799"], ["96799-123", "96798"]),
            (("BM", "BMU"), ["HM GX", "HMGX", "FL 07"], ["HM G7", "HM GXX"]),
            (("EG", "EGY"), ["3759914", "11511"], ["375991", "37599140"]),
            (("FM", "FSM"), ["96941-1234", "96941"], ["96941-12", "96945"]),
            (("GU", "GUM"), ["96910-1234", "96910"], ["96910-12", "96810"]),
            (("HT", "HTI"), ["HT6120", "6120"], ["HT612", "HT61200", "6120HT"]),
            (("IE", "IRL"), ["D6W F2C4", "D6WF2C4", "T37 F8HK"], ["D6X F2C4", "DW6 F2C4"]),
            (("IR", "IRN"), ["11936-12345", "1193653471"], ["119365347", "1193-653471"]),
            (("MH", "MHL"), ["96960-1234", "96970"], ["96960-12", "96961"]),
            (("MP", "MNP"), ["96950-1234", "96950"], ["96950-12", "96953"]),
            (("PR", "PRI"), ["00901-1234", "00901"], ["00901-12", "00801"]),
            (("PW", "PLW"), ["96939", "96940-1234", "96940"], ["96938", "96940-12"]),
            (("RS", "SRB"), ["456769", "24210"], ["2421", "4567690"]),
            (("SO", "SOM"), ["JH  09010", "JH 09010", "JH09010"], ["JH   09010", "09010"]),
            (
                ("TW", "TWN"),
                ["100057", "100-057", "100-41", "10041", "100"],
                ["1000", "1000570", "100-"],
            ),
            (("VI", "VIR"), ["00802-1222", "00802"], ["00802-12", "00902"]),
            (("VN", "VNM"), ["11517", "700000"], ["1151", "7000000"]),
        ],
    )
    def test_postal_code_current_and_older_forms(self, countries, valid, invalid):
        for country in countries:
            assert check_postal_code(valid, country=country) == [True] * len(valid)
            assert check_postal_code(invalid, country=country) == [False] * len(invalid)

    @pytest.mark.parametrize("country", COUNTRIES_WITH_FULL_DATA)
    def test_generated_postal_codes_are_valid(self, country):
        gen = LocaleGenerator(country, seed=1)
        postcodes = [gen.postcode() for _ in range(50)]
        assert [p for p in postcodes if not check_postal_code([p], country=country)[0]] == []

    # Most of the valid codes are examples from the addressing sheets of the Universal Postal Union
    @pytest.mark.parametrize(
        "countries,valid,invalid",
        [
            (("AX", "ALA"), ["22100", "AX-22100"], ["21100", "AX-2210"]),
            (("BF", "BFA"), ["10010", "91001"], ["1001", "100101"]),
            (("CD", "COD"), ["1003071", "3202011"], ["100307", "10030711"]),
            (("DJ", "DJI"), ["77101", "77601"], ["7710", "78101"]),
            (("GE", "GEO"), ["0100", "0160"], ["100", "01000"]),
            (("GG", "GGY"), ["GY1 1AA", "GY101AA"], ["GY1", "JE1 1AA"]),
            (("GH", "GHA"), ["GT-372", "GA-183-8164"], ["GA-18", "GA1838164", "GA-183-816"]),
            (("GN", "GIN"), ["001", "100"], ["01", "0010"]),
            (("GS", "SGS"), ["SIQQ 1ZZ"], ["FIQQ 1ZZ"]),
            (("GW", "GNB"), ["1000", "1011"], ["100", "10000"]),
            (("GY", "GUY"), ["4131519", "4212501"], ["413151", "41315190"]),
            (("HN", "HND"), ["CM1102", "31301"], ["1102", "CM110", "CMX102"]),
            (("IL", "ISR"), ["9414219", "71482"], ["941421", "94142190", "HELLO WORLD"]),
            (("IM", "IMN"), ["IM2 1AA", "IM99 1PS"], ["IM2", "GY1 1AA"]),
            (("JE", "JEY"), ["JE1 1AA", "JE23AB"], ["JE1", "IM2 1AA"]),
            (("JO", "JOR"), ["11937", "11190"], ["1193", "119370"]),
            (("KE", "KEN"), ["20100", "00100"], ["2010", "201000"]),
            (("KG", "KGZ"), ["720001", "722300"], ["72000", "7200010"]),
            (("KH", "KHM"), ["120209", "12000"], ["1202", "1202091"]),
            (("KI", "KIR"), ["KI0107", "KI0303"], ["0107", "KI107"]),
            (("KN", "KNA"), ["KN0101", "KN0902"], ["0101", "KN101"]),
            (("KW", "KWT"), ["54551", "13009"], ["5455", "545510"]),
            (("KZ", "KAZ"), ["010013", "Z00Y5M3", "L16T0H2"], ["01001", "Z00Y5M", "Z00Y5M33"]),
            (("LA", "LAO"), ["01160", "01000"], ["1160", "011600"]),
            (("LB", "LBN"), ["1107", "1107 2810", "11072810"], ["110", "1107 281"]),
            (("LC", "LCA"), ["LC05 201", "LC05  201", "LC05201"], ["05 201", "LC05 20"]),
            (("LR", "LBR"), ["1000", "4000"], ["100", "10000"]),
            (("LS", "LSO"), ["100"], ["10", "1000"]),
            (("MA", "MAR"), ["10000", "53000"], ["1000", "100000"]),
            (("ME", "MNE"), ["81000", "85330"], ["11000", "8100"]),
            (("MF", "MAF"), ["97150"], ["97133", "9715"]),
            (("MG", "MDG"), ["101", "501"], ["10", "5010"]),
            (("MM", "MMR"), ["1501007", "0505001", "11181"], ["150100", "15010071"]),
            (("MN", "MNG"), ["15120", "15160-0065"], ["1512", "15160-006"]),
            (("MS", "MSR"), ["MSR1110", "MSR1350"], ["1110", "MSR111"]),
            (("MT", "MLT"), ["ZTN 1073", "SLM1000"], ["ZTN 107", "1073"]),
            (("MU", "MUS"), ["42602", "R5135"], ["4260", "R513", "X5135"]),
            (("MV", "MDV"), ["20026", "22000"], ["2002", "200260"]),
            (("MW", "MWI"), ["102010", "309070"], ["10201", "1020100"]),
            (("MZ", "MOZ"), ["1100", "3314"], ["110", "11000"]),
            (("NA", "NAM"), ["12056", "10005"], ["1205", "120560"]),
            (("NR", "NRU"), ["NRU68"], ["NRU69", "68"]),
            (("NU", "NIU"), ["9974"], ["9975", "997"]),
            (("PS", "PSE"), ["P6100154", "P126"], ["6100154", "P610015"]),
            (("TL", "TLS"), ["TL10001", "TL42000"], ["10001", "TL1000"]),
            (("TT", "TTO"), ["500234", "150123"], ["50023", "5002340"]),
            (("TV", "TUV"), ["TUV150", "TUV710"], ["150", "TUV15"]),
            (("WS", "WSM"), ["WS1190", "WS1251"], ["1190", "WS119"]),
        ],
    )
    def test_postal_codes_of_more_countries(self, countries, valid, invalid):
        for country in countries:
            assert check_postal_code(valid, country=country) == [True] * len(valid)
            assert check_postal_code(invalid, country=country) == [False] * len(invalid)


class TestCheckUrl:
    def test_valid_http_url(self):
        assert check_url(["https://www.example.com"]) == [True]

    def test_invalid_url(self):
        assert check_url(["not a url"]) == [False]

    def test_none_returns_false(self):
        assert check_url([None]) == [False]

    def test_nan_returns_false(self):
        assert check_url([float("nan")]) == [False]


class TestCheckIpv4:
    def test_valid_ipv4(self):
        assert check_ipv4_address(["192.168.1.1"]) == [True]

    def test_invalid_ipv4(self):
        assert check_ipv4_address(["999.999.999.999"]) == [False]

    def test_leading_zeros_rejected(self):
        # `010` reads as octal to some resolvers, so it is not a valid octet.
        assert check_ipv4_address(["010.010.010.010", "1.2.3.04"]) == [False, False]

    def test_zero_octet_accepted(self):
        assert check_ipv4_address(["0.0.0.0"]) == [True]

    def test_none_returns_false(self):
        assert check_ipv4_address([None]) == [False]

    def test_nan_returns_false(self):
        assert check_ipv4_address([float("nan")]) == [False]


class TestCheckIpv6:
    def test_valid_ipv6(self):
        assert check_ipv6_address(["2001:0db8:85a3:0000:0000:8a2e:0370:7334"]) == [True]

    def test_invalid_ipv6(self):
        assert check_ipv6_address(["not::an::ipv6"]) == [False]

    def test_embedded_ipv4(self):
        assert check_ipv6_address(
            [
                "::ffff:192.0.2.128",
                "64:ff9b::192.0.2.33",
                "::ffff:256.1.1.1",
                "1:2:3:4:5:6:7:1.2.3.4",
            ]
        ) == [True, True, False, False]

    def test_none_returns_false(self):
        assert check_ipv6_address([None]) == [False]

    def test_nan_returns_false(self):
        assert check_ipv6_address([float("nan")]) == [False]


class TestCheckEmail:
    def test_valid_email(self):
        assert check_email(["user@example.com"]) == [True]

    def test_invalid_email(self):
        assert check_email(["notanemail"]) == [False]

    def test_none_returns_false(self):
        assert check_email([None]) == [False]

    def test_nan_returns_false(self):
        assert check_email([float("nan")]) == [False]


class TestCheckPhone:
    def test_valid_phone(self):
        assert check_phone(["+1-555-123-4567"]) == [True]

    def test_invalid_phone(self):
        assert check_phone(["abc"]) == [False]

    def test_none_returns_false(self):
        assert check_phone([None]) == [False]

    def test_nan_returns_false(self):
        assert check_phone([float("nan")]) == [False]

    def test_long_digit_run_fails_quickly(self):
        # A long run of digits that doesn't match at the end used to make the regex
        # backtrack for an exponential time (about 30 seconds for this value)
        start = time.perf_counter()
        assert check_phone(["1" * 30 + "x"]) == [False]
        assert time.perf_counter() - start < 1

    def test_fewer_than_seven_digits_rejected(self):
        # The phone spec documents "at least 7 digits total"; values shorter than that
        # (e.g. a 4-digit year, PIN or ID fragment) are not phone numbers.
        assert check_phone(["1234", "2024", "12-34", "123456"]) == [False] * 4

    def test_seven_digits_accepted(self):
        assert check_phone(["1234567", "123-4567", "123 4567"]) == [True, True, True]

    def test_documented_formats_still_valid(self):
        valid = [
            "+5-555-555-5555",
            "5-555-555-5555",
            "555-555-5555",
            "(555)555-5555",
            "+1 (555) 555 5555",
            "555.123.4567",
            "+1-555-123-4567",
        ]
        assert check_phone(valid) == [True] * len(valid)


class TestCheckMac:
    def test_valid_mac(self):
        assert check_mac(["AA:BB:CC:DD:EE:FF"]) == [True]

    def test_invalid_mac(self):
        assert check_mac(["not-a-mac"]) == [False]

    def test_mixed_separators(self):
        assert check_mac(["AA:BB-CC:DD-EE:FF", "AA-BB-CC-DD-EE:FF"]) == [False, False]

    def test_none_returns_false(self):
        assert check_mac([None]) == [False]

    def test_nan_returns_false(self):
        assert check_mac([float("nan")]) == [False]


class TestCheckSwiftBic:
    def test_valid_swift(self):
        assert check_swift_bic(["DEUTDEDB"]) == [True]

    def test_invalid_swift(self):
        assert check_swift_bic(["123"]) == [False]

    def test_none_returns_false(self):
        assert check_swift_bic([None]) == [False]

    def test_nan_returns_false(self):
        assert check_swift_bic([float("nan")]) == [False]


# The 38 IBAN registry countries that had no entry in the pattern table. One valid IBAN
# per country, taken from the examples in the SWIFT IBAN registry (v101); the Somali one
# is built from that country's BBAN layout with the check digits computed for it.
IBAN_REGISTRY_EXAMPLES = {
    "AE": "AE070331234567890123456",
    "AZ": "AZ21NABZ00000000137010001944",
    "BH": "BH67BMAG00001299123456",
    "BI": "BI4210000100010000332045181",
    "BY": "BY13NBRB3600900000002Z00AB00",
    "CR": "CR05015202001026284066",
    "DJ": "DJ2100010000000154000100186",
    "DO": "DO28BAGR00000001212453611324",
    "EG": "EG380019000500000000263180002",
    "FK": "FK88SC123456789012",
    "GT": "GT82TRAJ01020000001210029690",
    "HN": "HN88CABF00000000000250005469",
    "IQ": "IQ98NBIQ850123456789012",
    "JO": "JO94CBJO0010000000000131000302",
    "KW": "KW81CBKU0000000000001234560101",
    "KZ": "KZ86125KZT5004100100",
    "LC": "LC55HEMM000100010012001200023015",
    "LY": "LY83002048000020100120361",
    "MD": "MD24AG000225100013104168",
    "MN": "MN121234123456789123",
    "MR": "MR1300020001010000123456753",
    "NI": "NI45BAPR00000013000003558124",
    "OM": "OM810180000001299123456",
    "PK": "PK36SCBL0000001123456702",
    "PS": "PS92PALS000000000400123456702",
    "QA": "QA58DOHB00001234567890ABCDEFG",
    "RU": "RU0204452560040702810412345678901",
    "SC": "SC18SSCB11010000000000001497USD",
    "SD": "SD2129010501234001",
    "SO": "SO931000001234567890123",
    "ST": "ST23000200000289355710148",
    "SV": "SV62CENR00000000000000700025",
    "TL": "TL380080012345678910157",
    "UA": "UA213223130000026007233566001",
    "VA": "VA59001123000012345678",
    "VG": "VG96VPVG0000012345678901",
    "XK": "XK051212012345678906",
    "YE": "YE15CBYE0001018861234567891234",
}

# The three-letter (ISO 3166-1 alpha-3) code for each of them. Kosovo has none.
IBAN_REGISTRY_ALPHA3 = {
    "AE": "ARE",
    "AZ": "AZE",
    "BH": "BHR",
    "BI": "BDI",
    "BY": "BLR",
    "CR": "CRI",
    "DJ": "DJI",
    "DO": "DOM",
    "EG": "EGY",
    "FK": "FLK",
    "GT": "GTM",
    "HN": "HND",
    "IQ": "IRQ",
    "JO": "JOR",
    "KW": "KWT",
    "KZ": "KAZ",
    "LC": "LCA",
    "LY": "LBY",
    "MD": "MDA",
    "MN": "MNG",
    "MR": "MRT",
    "NI": "NIC",
    "OM": "OMN",
    "PK": "PAK",
    "PS": "PSE",
    "QA": "QAT",
    "RU": "RUS",
    "SC": "SYC",
    "SD": "SDN",
    "SO": "SOM",
    "ST": "STP",
    "SV": "SLV",
    "TL": "TLS",
    "UA": "UKR",
    "VA": "VAT",
    "VG": "VGB",
    "YE": "YEM",
}


class TestIbanRegistryCountries:
    @pytest.mark.parametrize("country", sorted(IBAN_REGISTRY_EXAMPLES))
    def test_iban_of_the_country_passes(self, country):
        assert check_iban([IBAN_REGISTRY_EXAMPLES[country]], country=country) == [True]

    @pytest.mark.parametrize("country", sorted(IBAN_REGISTRY_EXAMPLES))
    def test_iban_of_another_country_fails(self, country):
        # A German IBAN has valid check digits, so only the country pattern can reject it
        assert check_iban(["DE89370400440532013000"], country=country) == [False]

    @pytest.mark.parametrize("country", sorted(IBAN_REGISTRY_EXAMPLES))
    def test_iban_of_the_wrong_length_fails(self, country):
        iban = IBAN_REGISTRY_EXAMPLES[country]
        pattern = regex_iban(country)
        assert re.fullmatch(pattern, iban) is not None
        assert re.fullmatch(pattern, iban[:-1]) is None

    @pytest.mark.parametrize("country,alpha3", sorted(IBAN_REGISTRY_ALPHA3.items()))
    def test_three_letter_code_uses_the_same_pattern(self, country, alpha3):
        assert regex_iban(alpha3) == regex_iban(country)
        assert check_iban([IBAN_REGISTRY_EXAMPLES[country]], country=alpha3) == [True]
        assert check_iban(["DE89370400440532013000"], country=alpha3) == [False]
