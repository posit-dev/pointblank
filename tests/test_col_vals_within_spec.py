import os

import pytest

import ibis
import pandas as pd
import polars as pl

from pointblank.validate import Validate


IBAN_VALID = {
    "AT": [
        "AT582774098454337653",
        "AT220332087576467472",
    ],
    "DE": [
        "DE06495352657836424132",
        "DE09121688720378475751",
    ],
    "GB": [
        "GB39MUJS50172570996370",
        "GB14SIPV86193224493527",
    ],
}

POSTAL_CODE_VALID = {
    "US": ["99553", "36264", "71660", "85225", "90309"],
    "CA": ["L6M 3V5", "V7G 1V1", "B2X 1R5", "E2K 1H3", "M4Y 3C1"],
    "DE": ["01945", "03119", "08393", "36457", "99996"],
}

CREDIT_CARD_VALID = [
    "340000000000009",  # American Express
    "378734493671000",  # American Express Corporate
    "6703444444444449",  # Bancontact
    "4035501000000008",  # Cartes Bancaires
    "6011000000000004",  # Discover
    "5500000000000004",  # MasterCard
    "4012888888881881",  # Visa
]

CREDIT_CARD_INVALID = [
    "ABCDEFJHIGK",
    "340000000000000",
    "378734493671001",
    "5500000000000005",
]

VIN_VALID = [
    "1FTEW1E41KKD70581",
    "ZARBAAB46LM355009",
    "JTEBH3FJ60K093139",
    "1HD1FS4178Y631180",
]

VIN_INVALID = [
    "7A8GK4M0706100372",
    "WVWZZZ1KZ7U022191",
]

ISBN_10_VALID = [
    "1101907932",
    "0375712356",
    "0307957802",
    "067940581X",
]

ISBN_13_VALID = [
    "978-1101907931",
    "978-0375712357",
    "978-0307957801",
]

ISBN_10_INVALID = [
    "1101907931",
    "0375712358",
]

ISBN_13_INVALID = [
    "978-1101907930",
    "978-0375712358",
]

SWIFT_BIC_VALID = [
    "RBOSGGSX",
    "RZTIAT22263",
    "BCEELULL",
    "MARKDEFF",
]

SWIFT_BIC_INVALID = [
    "CE1EL2LLFFF",  # Invalid: digits in bank code
    "E31DCLLFFF",  # Invalid: digits in bank code
]

PHONE_VALID = [
    "+5-555-555-5555",
    "5-555-555-5555",
    "555-555-5555",
    "(555)555-5555",
    "+1 (555) 555 5555",
]

PHONE_INVALID = [
    "",
    "123",
    "text",
]

MAC_VALID = [
    "01-2d-4c-ef-89-ab",
    "01-2D-4C-EF-89-AB",
    "01:2d:4c:ef:89:ab",
    "01:2D:4C:EF:89:AB",
]

MAC_INVALID = [
    "999999999",
    "01-2d-4c-ef-89-ab-06",
    "text",
    "01:2d-4c:ef-89:ab",
    "01-2d-4c-ef-89:ab",
]

EMAIL_VALID = [
    "test@test.com",
    "mail+mail@example.com",
    "mail.email@e.test.com",
]

EMAIL_INVALID = [
    "",
    "test",
    "@test.com",
    "mail@example",
    ".mail@example.com",
    "mail.@example.com",
    "first..last@example.com",
]

URL_VALID = [
    "http://foo.com/blah_blah",
    "https://www.example.com/foo/?bar=baz&inga=42&quux",
    "ftp://foo.bar/baz",
]

URL_INVALID = [
    "http://",
    "foo.com",
    "http:// shouldfail.com",
    "http://a b.com",
    "http://a ",
    "http://a\tb.com",
]

IPV4_ADDRESS_VALID = [
    "93.184.220.20",
    "161.148.172.130",
    "0.0.0.0",
    "255.255.255.255",
]

IPV4_ADDRESS_INVALID = [
    "256.255.255.255",
    "2001:0db8:0000:85a3:0000:0000:ac1f:8001",
    "",
    # A leading zero reads as octal to some resolvers, so it is not an octet.
    "010.010.010.010",
    "1.2.3.04",
]

IPV6_ADDRESS_VALID = [
    "2001:0db8:0000:85a3:0000:0000:ac1f:8001",
    "2001:db8:0:85a3:0:0:ac1f:8001",
    "::ffff:192.0.2.128",
    "64:ff9b::192.0.2.33",
    "1:2:3:4:5:6:1.2.3.4",
    "2001:db8:122:344::192.0.2.33",
]

IPV6_ADDRESS_INVALID = [
    "0db8:0000:85a3:0000:0000:ac1f:8001",
    "93.184.220.20",
    "::ffff:256.1.1.1",
    "::ffff:1.2.3.4.5",
    "1:2:3:4:5:6:7:1.2.3.4",
    "1:2:3:4:5:6::1.2.3.4",
]


@pytest.fixture
def email_valid_pl():
    return pl.DataFrame({"email": EMAIL_VALID})


@pytest.fixture
def email_valid_pd():
    return pd.DataFrame({"email": EMAIL_VALID})


@pytest.fixture
def email_valid_duckdb(tmp_path):
    """Create a temporary DuckDB database with email data."""
    db_path = tmp_path / "email_test.ddb"
    con = ibis.connect(f"duckdb://{db_path}")

    # Create table with email data
    df = pl.DataFrame({"email": EMAIL_VALID})
    con.create_table("email_data", df, overwrite=True)

    return con.table("email_data")


@pytest.fixture
def email_valid_sqlite(tmp_path):
    """Create a temporary SQLite database with email data."""
    db_path = tmp_path / "email_test.sqlite"
    con = ibis.sqlite.connect(db_path)

    # Create table with email data
    df = pl.DataFrame({"email": EMAIL_VALID})
    con.create_table("email_data", df, overwrite=True)

    return con.table("email_data")


@pytest.fixture
def credit_card_valid_pl():
    return pl.DataFrame({"card": CREDIT_CARD_VALID})


@pytest.fixture
def credit_card_valid_pd():
    return pd.DataFrame({"card": CREDIT_CARD_VALID})


@pytest.fixture
def credit_card_valid_duckdb(tmp_path):
    """Create a temporary DuckDB database with credit card data."""
    db_path = tmp_path / "card_test.ddb"
    con = ibis.connect(f"duckdb://{db_path}")

    df = pl.DataFrame({"card": CREDIT_CARD_VALID})
    con.create_table("card_data", df, overwrite=True)

    return con.table("card_data")


@pytest.fixture
def credit_card_valid_sqlite(tmp_path):
    """Create a temporary SQLite database with credit card data."""
    db_path = tmp_path / "card_test.sqlite"
    con = ibis.sqlite.connect(db_path)

    df = pl.DataFrame({"card": CREDIT_CARD_VALID})
    con.create_table("card_data", df, overwrite=True)

    return con.table("card_data")


@pytest.mark.parametrize(
    "fixture_name",
    ["email_valid_pl", "email_valid_pd", "email_valid_duckdb", "email_valid_sqlite"],
)
def test_email_validation_valid(fixture_name, request):
    """Test valid email addresses across different backends."""
    tbl = request.getfixturevalue(fixture_name)

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="email", spec="email").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(EMAIL_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_email_validation_invalid():
    """Test invalid email addresses."""
    tbl = pl.DataFrame({"email": EMAIL_INVALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="email", spec="email").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(EMAIL_INVALID)


@pytest.mark.parametrize(
    "fixture_name",
    [
        "credit_card_valid_pl",
        "credit_card_valid_pd",
        "credit_card_valid_duckdb",
        "credit_card_valid_sqlite",
    ],
)
def test_credit_card_validation_valid(fixture_name, request):
    """Test valid credit card numbers across different backends."""
    tbl = request.getfixturevalue(fixture_name)

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="card", spec="credit_card").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(CREDIT_CARD_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_credit_card_validation_invalid():
    """Test invalid credit card numbers."""
    tbl = pl.DataFrame({"card": CREDIT_CARD_INVALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="card", spec="credit_card").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(CREDIT_CARD_INVALID)


@pytest.mark.parametrize("country", ["AT", "DE", "GB"])
def test_iban_validation_valid(country):
    """Test valid IBANs for different countries."""
    tbl = pl.DataFrame({"iban": IBAN_VALID[country]})

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="iban", spec=f"iban[{country}]")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(IBAN_VALID[country])
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("country,column", [("US", "zip"), ("CA", "postal_code"), ("DE", "plz")])
def test_postal_code_validation_valid(country, column):
    """Test valid postal codes for different countries."""
    tbl = pl.DataFrame({column: POSTAL_CODE_VALID[country]})

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns=column, spec=f"postal_code[{country}]")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(POSTAL_CODE_VALID[country])
    assert validation.n_failed(i=1, scalar=True) == 0


def test_vin_validation_valid():
    """Test valid VINs."""
    tbl = pl.DataFrame({"vin": VIN_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="vin", spec="vin").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(VIN_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_vin_validation_invalid():
    """Test invalid VINs."""
    tbl = pl.DataFrame({"vin": VIN_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="vin", spec="vin").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(VIN_INVALID)


@pytest.mark.parametrize(
    "spec, valid, invalid",
    [("vin", VIN_VALID, VIN_INVALID), ("credit_card", CREDIT_CARD_VALID, CREDIT_CARD_INVALID)],
)
def test_checksum_spec_validation_polars_lazy(spec, valid, invalid):
    """Test checksum specs on a Polars LazyFrame, which isn't an Ibis table."""
    tbl = pl.LazyFrame({"x": valid + invalid})

    validation = Validate(data=tbl).col_vals_within_spec(columns="x", spec=spec).interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(valid)
    assert validation.n_failed(i=1, scalar=True) == len(invalid)


def test_isbn_10_validation_valid():
    """Test valid ISBN-10 numbers."""
    tbl = pl.DataFrame({"isbn": ISBN_10_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="isbn", spec="isbn").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(ISBN_10_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_isbn_13_validation_valid():
    """Test valid ISBN-13 numbers."""
    tbl = pl.DataFrame({"isbn": ISBN_13_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="isbn", spec="isbn").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(ISBN_13_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_isbn_10_validation_invalid():
    """Test invalid ISBN-10 numbers."""
    tbl = pl.DataFrame({"isbn": ISBN_10_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="isbn", spec="isbn").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(ISBN_10_INVALID)


def test_isbn_13_validation_invalid():
    """Test invalid ISBN-13 numbers."""
    tbl = pl.DataFrame({"isbn": ISBN_13_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="isbn", spec="isbn").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(ISBN_13_INVALID)


@pytest.mark.parametrize(
    "spec, n_passed",
    [("isbn", 2), ("isbn-10", 1), ("isbn-13", 1), ("ISBN-13", 1)],
)
def test_isbn_length_specs(spec, n_passed):
    """Test that `"isbn-10"` and `"isbn-13"` only pass ISBNs of their own length."""
    tbl = pl.DataFrame({"isbn": ["0-306-40615-2", "978-0-306-40615-7"]})

    validation = Validate(data=tbl).col_vals_within_spec(columns="isbn", spec=spec).interrogate()

    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 2 - n_passed


def test_phone_validation_valid():
    """Test valid phone numbers."""
    tbl = pl.DataFrame({"phone": PHONE_VALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="phone", spec="phone").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(PHONE_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_phone_validation_invalid():
    """Test invalid phone numbers."""
    tbl = pl.DataFrame({"phone": PHONE_INVALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="phone", spec="phone").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(PHONE_INVALID)


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame], ids=["polars", "pandas"])
def test_phone_requires_seven_digits(frame):
    """The phone spec enforces its documented "at least 7 digits" minimum."""
    short = ["1234", "2024", "12-34", "123456"]
    tbl = frame({"phone": short})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="phone", spec="phone").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(short)

    ok = frame({"phone": ["1234567", "123-4567", "555-555-5555"]})
    validation = Validate(data=ok).col_vals_within_spec(columns="phone", spec="phone").interrogate()
    assert validation.n_passed(i=1, scalar=True) == 3
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame], ids=["polars", "pandas"])
def test_mac_validation_valid(frame):
    """Test valid MAC addresses."""
    tbl = frame({"mac": MAC_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="mac", spec="mac").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(MAC_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame], ids=["polars", "pandas"])
def test_mac_validation_invalid(frame):
    """Test invalid MAC addresses."""
    tbl = frame({"mac": MAC_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="mac", spec="mac").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(MAC_INVALID)


def test_swift_bic_validation_valid():
    """Test valid SWIFT/BIC codes."""
    tbl = pl.DataFrame({"swift": SWIFT_BIC_VALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="swift", spec="swift").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == len(SWIFT_BIC_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_swift_bic_validation_invalid():
    """Test invalid SWIFT/BIC codes."""
    tbl = pl.DataFrame({"swift": SWIFT_BIC_INVALID})

    validation = (
        Validate(data=tbl).col_vals_within_spec(columns="swift", spec="swift").interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(SWIFT_BIC_INVALID)


def test_url_validation_valid():
    """Test valid URLs."""
    tbl = pl.DataFrame({"url": URL_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="url", spec="url").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(URL_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_url_validation_invalid():
    """Test invalid URLs."""
    tbl = pl.DataFrame({"url": URL_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="url", spec="url").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(URL_INVALID)


def test_ipv4_validation_valid():
    """Test valid IPv4 addresses."""
    tbl = pl.DataFrame({"ip": IPV4_ADDRESS_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="ip", spec="ipv4").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(IPV4_ADDRESS_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


def test_ipv4_validation_invalid():
    """Test invalid IPv4 addresses."""
    tbl = pl.DataFrame({"ip": IPV4_ADDRESS_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="ip", spec="ipv4").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(IPV4_ADDRESS_INVALID)


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame], ids=["polars", "pandas"])
def test_ipv6_validation_valid(frame):
    """Test valid IPv6 addresses."""
    tbl = frame({"ip": IPV6_ADDRESS_VALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="ip", spec="ipv6").interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(IPV6_ADDRESS_VALID)
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("frame", [pl.DataFrame, pd.DataFrame], ids=["polars", "pandas"])
def test_ipv6_validation_invalid(frame):
    """Test invalid IPv6 addresses."""
    tbl = frame({"ip": IPV6_ADDRESS_INVALID})

    validation = Validate(data=tbl).col_vals_within_spec(columns="ip", spec="ipv6").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == len(IPV6_ADDRESS_INVALID)


def test_na_pass_false():
    """Test that NA values fail when na_pass=False."""
    tbl = pl.DataFrame({"email": ["test@test.com", None, "invalid"]})

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="email", spec="email", na_pass=False)
        .interrogate()
    )

    # Should have 1 pass, 2 fails (None and "invalid")
    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 2


def test_na_pass_true():
    """Test that NA values pass when na_pass=True."""
    tbl = pl.DataFrame({"email": ["test@test.com", None, "invalid"]})

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="email", spec="email", na_pass=True)
        .interrogate()
    )

    # Should have 2 passes (valid email and None), 1 fail ("invalid")
    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_failed(i=1, scalar=True) == 1


def test_regex_specs_no_materialization_ibis():
    """
    Test that regex-based specs (email, url, phone, etc.) don't materialize Ibis tables.

    This verifies that simple regex validations use Narwhals directly,
    avoiding data transfer from remote databases.
    """
    # Create a DuckDB table with email data
    con = ibis.connect("duckdb://")
    data = {
        "id": [1, 2, 3, 4],
        "email": [
            "valid@example.com",
            "another.valid@test.org",
            "invalid-email",
            None,
        ],
    }
    tbl = con.create_table("email_test", data, overwrite=True)

    # Validate emails - should NOT materialize the table
    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="email", spec="email", na_pass=False)
        .interrogate()
    )

    # Verify results are correct
    assert validation.n_passed(i=1, scalar=True) == 2  # Two valid emails
    assert validation.n_failed(i=1, scalar=True) == 2  # Invalid email + None

    # Test other regex-based specs to ensure they all work without materialization
    specs_to_test = [
        ("url", ["https://example.com", "ftp://test.org", "not-a-url", None]),
        ("phone", ["+1-555-123-4567", "555.123.4567", "invalid", None]),
        ("ipv4", ["192.168.1.1", "10.0.0.1", "999.999.999.999", None]),
        ("mac", ["00:1B:44:11:3A:B7", "00-1B-44-11-3A-B7", "invalid", None]),
        ("swift_bic", ["DEUTDEFF", "NEDSZAJJ", "invalid", None]),
    ]

    for spec, test_data in specs_to_test:
        data = {"id": list(range(len(test_data))), "value": test_data}
        tbl = con.create_table(f"{spec}_test", data, overwrite=True)

        validation = (
            Validate(data=tbl)
            .col_vals_within_spec(columns="value", spec=spec, na_pass=False)
            .interrogate()
        )

        # Each spec has 2 valid values, 2 invalid (including None)
        assert validation.n_passed(i=1, scalar=True) == 2, f"Failed for spec: {spec}"
        assert validation.n_failed(i=1, scalar=True) == 2, f"Failed for spec: {spec}"


@pytest.fixture
def vin_test_data_duckdb():
    """Create DuckDB table with VIN test data."""
    con = ibis.connect("duckdb://")

    data = {
        "id": [1, 2, 3, 4, 5],
        "vin": [
            "1HGBH41JXMN109186",  # Valid VIN
            "1M8GDM9AXKP042788",  # Valid VIN
            "1HGBH41JXM0109186",  # Invalid (contains 'O')
            "1HGBH41JXMN10918",  # Invalid (too short)
            None,  # NULL
        ],
    }

    return con.create_table("vin_data", data, overwrite=True)


@pytest.fixture
def vin_test_data_sqlite():
    """Create SQLite table with VIN test data."""
    con = ibis.connect("sqlite://")

    data = {
        "id": [1, 2, 3, 4, 5],
        "vin": [
            "1HGBH41JXMN109186",  # Valid VIN
            "1M8GDM9AXKP042788",  # Valid VIN
            "1HGBH41JXM0109186",  # Invalid (contains 'O')
            "1HGBH41JXMN10918",  # Invalid (too short)
            None,  # NULL
        ],
    }

    return con.create_table("vin_data", data, overwrite=True)


@pytest.fixture
def credit_card_test_data_duckdb():
    """Create DuckDB table with credit card test data."""
    con = ibis.connect("duckdb://")

    data = {
        "id": [1, 2, 3, 4, 5, 6, 7, 8],
        "card_number": [
            "4532015112830366",  # Valid Visa
            "5425233430109903",  # Valid Mastercard
            "374245455400126",  # Valid Amex (15 digits)
            "4532-0151-1283-0366",  # Valid Visa with hyphens
            "4532 0151 1283 0366",  # Valid Visa with spaces
            "4532015112830367",  # Invalid (wrong check digit)
            "1234567890123",  # Invalid (fails Luhn)
            None,  # NULL
        ],
    }

    return con.create_table("card_data", data, overwrite=True)


@pytest.fixture
def credit_card_test_data_sqlite():
    """Create SQLite table with credit card test data."""
    con = ibis.connect("sqlite://")

    data = {
        "id": [1, 2, 3, 4, 5, 6, 7, 8],
        "card_number": [
            "4532015112830366",  # Valid Visa
            "5425233430109903",  # Valid Mastercard
            "374245455400126",  # Valid Amex (15 digits)
            "4532-0151-1283-0366",  # Valid Visa with hyphens
            "4532 0151 1283 0366",  # Valid Visa with spaces
            "4532015112830367",  # Invalid (wrong check digit)
            "1234567890123",  # Invalid (fails Luhn)
            None,  # NULL
        ],
    }

    return con.create_table("card_data", data, overwrite=True)


def test_vin_validation_duckdb_basic(vin_test_data_duckdb):
    """Test basic VIN validation with DuckDB (database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=vin_test_data_duckdb,
        column="vin",
        values={"spec": "vin"},
        na_pass=False,
    )

    # Execute to check results
    result_df = result.execute()

    # First two VINs should be valid
    assert result_df["pb_is_good_"][0] == True
    assert result_df["pb_is_good_"][1] == True

    # Third VIN invalid (contains 'O')
    assert result_df["pb_is_good_"][2] == False

    # Fourth VIN invalid (too short)
    assert result_df["pb_is_good_"][3] == False

    # Fifth is NULL, should fail with na_pass=False
    assert result_df["pb_is_good_"][4] == False


def test_vin_validation_duckdb_na_pass(vin_test_data_duckdb):
    """Test VIN validation with na_pass=True (DuckDB, database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=vin_test_data_duckdb,
        column="vin",
        values={"spec": "vin"},
        na_pass=True,
    )

    # Execute to check results
    result_df = result.execute()

    # NULL should pass with na_pass=True
    assert result_df["pb_is_good_"][4] == True


def test_vin_validation_sqlite_basic(vin_test_data_sqlite):
    """Test basic VIN validation with SQLite (database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=vin_test_data_sqlite,
        column="vin",
        values={"spec": "vin"},
        na_pass=False,
    )

    # Execute to check results
    result_df = result.execute()

    # First two VINs should be valid
    assert result_df["pb_is_good_"][0] == True
    assert result_df["pb_is_good_"][1] == True

    # Third VIN invalid (contains 'O')
    assert result_df["pb_is_good_"][2] == False

    # Fourth VIN invalid (too short)
    assert result_df["pb_is_good_"][3] == False

    # Fifth is NULL, should fail with na_pass=False
    assert result_df["pb_is_good_"][4] == False


def test_vin_validation_no_materialization(vin_test_data_duckdb):
    """
    Verify that database-native validation doesn't materialize data.

    This test confirms that the validation is performed as a lazy Ibis expression
    and only executed when explicitly called.
    """
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=vin_test_data_duckdb,
        column="vin",
        values={"spec": "vin"},
        na_pass=False,
    )

    # Result should still be an Ibis table (not materialized)
    assert hasattr(result, "execute")

    # Should be able to chain more operations without executing
    filtered = result.filter(result["pb_is_good_"] == True)
    assert hasattr(filtered, "execute")

    # Only materialize when we explicitly execute
    materialized = filtered.execute()
    assert len(materialized) == 2  # Only 2 valid VINs


def test_unsupported_spec_raises_error(vin_test_data_duckdb):
    """Test that unsupported specs raise NotImplementedError."""
    from pointblank._interrogation import interrogate_within_spec_db

    with pytest.raises(NotImplementedError, match="Database-native validation for 'email'"):
        interrogate_within_spec_db(
            tbl=vin_test_data_duckdb,
            column="vin",
            values={"spec": "email"},
            na_pass=False,
        )


def test_fallback_to_regular_for_non_ibis():
    """Test that non-Ibis tables fall back to regular implementation."""
    from pointblank._interrogation import interrogate_within_spec_db

    # Create a Polars DataFrame
    df = pl.DataFrame(
        {
            "vin": [
                "1HGBH41JXMN109186",  # Valid
                "1HGBH41JXM0109186",  # Invalid (contains 'O')
            ]
        }
    )

    # Should fall back to regular implementation (which will work)
    result = interrogate_within_spec_db(
        tbl=df,
        column="vin",
        values={"spec": "vin"},
        na_pass=False,
    )

    # Result should be a Polars DataFrame (not Ibis)
    assert isinstance(result, pl.DataFrame)
    assert "pb_is_good_" in result.columns


def test_credit_card_validation_duckdb_basic(credit_card_test_data_duckdb):
    """Test basic credit card validation with DuckDB (database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=credit_card_test_data_duckdb,
        column="card_number",
        values={"spec": "credit_card"},
        na_pass=False,
    )

    # Execute to check results
    result_df = result.execute()

    # First five should be valid (including formatted ones)
    assert result_df["pb_is_good_"][0] == True  # Valid Visa
    assert result_df["pb_is_good_"][1] == True  # Valid Mastercard
    assert result_df["pb_is_good_"][2] == True  # Valid Amex
    assert result_df["pb_is_good_"][3] == True  # Valid with hyphens
    assert result_df["pb_is_good_"][4] == True  # Valid with spaces

    # Sixth should be invalid (wrong check digit)
    assert result_df["pb_is_good_"][5] == False

    # Seventh should be invalid (fails Luhn)
    assert result_df["pb_is_good_"][6] == False

    # Eighth is NULL, should fail with na_pass=False
    assert result_df["pb_is_good_"][7] == False


def test_credit_card_validation_duckdb_na_pass(credit_card_test_data_duckdb):
    """Test credit card validation with na_pass=True (DuckDB, database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=credit_card_test_data_duckdb,
        column="card_number",
        values={"spec": "credit_card"},
        na_pass=True,
    )

    # Execute to check results
    result_df = result.execute()

    # NULL should pass with na_pass=True
    assert result_df["pb_is_good_"][7] == True


def test_credit_card_validation_sqlite_basic(credit_card_test_data_sqlite):
    """Test basic credit card validation with SQLite (database-native)."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=credit_card_test_data_sqlite,
        column="card_number",
        values={"spec": "credit_card"},
        na_pass=False,
    )

    # Execute to check results
    result_df = result.execute()

    # First five should be valid
    assert result_df["pb_is_good_"][0] == True
    assert result_df["pb_is_good_"][1] == True
    assert result_df["pb_is_good_"][2] == True
    assert result_df["pb_is_good_"][3] == True
    assert result_df["pb_is_good_"][4] == True

    # Invalid cards should fail
    assert result_df["pb_is_good_"][5] == False
    assert result_df["pb_is_good_"][6] == False
    assert result_df["pb_is_good_"][7] == False


def test_credit_card_validation_no_materialization(credit_card_test_data_duckdb):
    """Verify that database-native credit card validation doesn't materialize data."""
    from pointblank._interrogation import interrogate_within_spec_db

    result = interrogate_within_spec_db(
        tbl=credit_card_test_data_duckdb,
        column="card_number",
        values={"spec": "credit_card"},
        na_pass=False,
    )

    # Result should still be an Ibis table (not materialized)
    assert hasattr(result, "execute")

    # Should be able to chain more operations without executing
    filtered = result.filter(result["pb_is_good_"] == True)
    assert hasattr(filtered, "execute")

    # Only materialize when we explicitly execute
    materialized = filtered.execute()
    assert len(materialized) == 5  # 5 valid credit cards


@pytest.mark.parametrize("backend", ["duckdb://", "sqlite://"])
@pytest.mark.parametrize("na_pass", [False, True])
def test_credit_card_validation_ibis_rejects_invalid_chars(backend, na_pass):
    """Test that Ibis credit card validation rejects letters, symbols, tabs, and newlines."""
    con = ibis.connect(backend)
    data = {
        "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "card": [
            "4532015112830366",  # valid
            "4532 0151 1283 0366",  # valid with spaces
            "4532-0151-1283-0366",  # valid with hyphens
            "a000000000000002",  # invalid letter (passes Luhn if non-digits map to -1)
            "!000000000000002",  # invalid symbol
            "\t000000000000002",  # invalid tab
            "000000000000005\n",  # invalid trailing newline
            "000000000000005\r",  # invalid trailing carriage return
            None,  # NULL
        ],
    }
    tbl = con.create_table("card_invalid_chars", data, overwrite=True)

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="card", spec="credit_card", na_pass=na_pass)
        .interrogate()
    )

    expected_failed_ids = {4, 5, 6, 7, 8} if na_pass else {4, 5, 6, 7, 8, 9}
    assert validation.n_passed(i=1, scalar=True) == len(data["id"]) - len(expected_failed_ids)
    assert validation.n_failed(i=1, scalar=True) == len(expected_failed_ids)

    failed = validation.get_data_extracts(i=1, frame=True)
    assert set(failed["id"]) == expected_failed_ids


@pytest.mark.parametrize("backend", ["duckdb://", "sqlite://"])
@pytest.mark.parametrize("na_pass", [False, True])
def test_vin_validation_ibis_rejects_invalid_chars(backend, na_pass):
    """Test that Ibis VIN validation rejects symbols, spaces, hyphens, and non-ASCII chars."""
    con = ibis.connect(backend)
    data = {
        "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "vin": [
            "1HGBH41JXMN109186",  # valid uppercase
            "1m8gdm9axkp042788",  # valid lowercase
            "1M8GDM9AXKP!42788",  # invalid symbol replacing '0'
            "1M8GDM9AXKP$42788",  # invalid symbol replacing '0'
            "1M8GDM9AXKP 42788",  # invalid space replacing '0'
            "1M8GDM9AXKP-42788",  # invalid hyphen replacing '0'
            "1M8GDM9AXKP\u00e942788",  # invalid non-ASCII letter replacing '0'
            "1M8GDM9AXKP04\u017f788",  # invalid non-ASCII char that uppercases to 'S'
            None,  # NULL
        ],
    }
    tbl = con.create_table("vin_invalid_chars", data, overwrite=True)

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="vin", spec="vin", na_pass=na_pass)
        .interrogate()
    )

    expected_failed_ids = {3, 4, 5, 6, 7, 8} if na_pass else {3, 4, 5, 6, 7, 8, 9}
    assert validation.n_passed(i=1, scalar=True) == len(data["id"]) - len(expected_failed_ids)
    assert validation.n_failed(i=1, scalar=True) == len(expected_failed_ids)

    failed = validation.get_data_extracts(i=1, frame=True)
    assert set(failed["id"]) == expected_failed_ids


@pytest.mark.parametrize("backend", ["duckdb://", "sqlite://"])
@pytest.mark.parametrize("na_pass", [False, True])
def test_vin_validation_ibis_numeric_check_digit(backend, na_pass):
    """Test that Ibis VIN validation accepts valid numeric check digits on DuckDB and SQLite."""
    con = ibis.connect(backend)
    data = {
        "id": [1, 2, 3, 4, 5],
        "vin": [
            "1HD1FS4178Y631180",  # valid check digit '7'
            "JH4TB2H26CC000000",  # valid check digit '6'
            "1HGBH41JXMN109186",  # valid check digit 'X'
            "1HD1FS4188Y631180",  # wrong check digit ('8' instead of '7')
            None,  # NULL
        ],
    }
    tbl = con.create_table("vin_numeric_check_digit", data, overwrite=True)

    validation = (
        Validate(data=tbl)
        .col_vals_within_spec(columns="vin", spec="vin", na_pass=na_pass)
        .interrogate()
    )

    expected_failed_ids = {4} if na_pass else {4, 5}
    assert validation.n_passed(i=1, scalar=True) == len(data["id"]) - len(expected_failed_ids)
    assert validation.n_failed(i=1, scalar=True) == len(expected_failed_ids)

    failed = validation.get_data_extracts(i=1, frame=True)
    assert set(failed["id"]) == expected_failed_ids


# A valid value of each of these specs, which fails with a line break at its end
LINE_BREAK_SPECS = {
    "ipv4": "1.2.3.4",
    "ipv6": "::1",
    "email": "a@b.co",
    "mac": "00:1A:2B:3C:4D:5E",
    "url": "https://a.co",
    "phone": "555 1234",
    "swift": "DEUTDEFF",
    "vin": "1HGCM82633A004352",
    "postal_code[US]": "12345",
}


@pytest.fixture(scope="module")
def spark():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("PointblankWithinSpecTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb", "sqlite", "pyspark"])
@pytest.mark.parametrize("spec", list(LINE_BREAK_SPECS))
def test_a_value_with_a_line_break_fails_on_every_backend(request, backend, spec):
    """
    `$` matches before a final line break with Python's `re` (pandas and SQLite) and with Java's
    regex (PySpark), but only at the true end with Polars and DuckDB, so a value ending in a line
    break used to pass on some backends and fail on others.
    """
    valid = LINE_BREAK_SPECS[spec]
    values = [valid] + [valid + end for end in ("\n", "\r", "\r\n", "\N{LINE SEPARATOR}")]
    df = pl.DataFrame({"value": values})

    if backend == "pandas":
        # (with object strings, which use Python's `re`)
        tbl = pd.DataFrame({"value": pd.Series(values, dtype=object)})
    elif backend == "duckdb":
        tbl = ibis.memtable(df)
    elif backend == "sqlite":
        con = ibis.sqlite.connect()
        con.create_table("line_breaks", df, overwrite=True)
        tbl = con.table("line_breaks")
    elif backend == "pyspark":
        spark = request.getfixturevalue("spark")
        tbl = spark.createDataFrame([(value,) for value in values], "value string")
    else:
        tbl = df

    validation = Validate(data=tbl).col_vals_within_spec(columns="value", spec=spec).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 4
