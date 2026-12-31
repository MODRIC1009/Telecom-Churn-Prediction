import pytest

from backend.pdf_quotes import ooredoo, tourist, vodafone


def test_struck_duration_does_not_shift_other_prices():
    main = ("New Hala Super Recharge Denomination Super 15 Super 40 Super 50 "
            "Super 65 Super 75 Super 125 Super 250 Price (QAR) 15 40 50 65 75 125 250 "
            "Local Data (GB) 1 2 3 4 5 6 7 Local Minutes 10 20 30 40 50 60 70 "
            "Allowance Validity (days) 7 10 28 28 28 28 28 180 Passes (number)")
    data = ("Mobile Local Data Recharge are offered Denomination (QR) 1 2 3 4 5 6 7 8 9 10 11 "
            "Allowance (GB) 1 2 3 4 5 6 7 8 9 10 11 Validity (days) 2 7 3 14 28 28 28 28 28 28 28 Figure 13")
    rows = ooredoo(main, data)
    assert [r[2] for r in rows[:7]] == [7, 28, 28, 28, 28, 28, 180]
    with pytest.raises(ValueError):
        ooredoo(main.replace("7 10", "7 12"), data)


def test_vodafone_excludes_non_table_promotions():
    page = "Tariff Document: Consumer 5 15 1.5GB 5 4.3. My Best Offer 25 12GB 3 "
    assert vodafone("Price (QR) Data Validity (Days)", page) == [(1.5, 0, 5, 15)]
    with pytest.raises(ValueError):
        vodafone("Wrong units", page)
    with pytest.raises(ValueError):
        tourist("Free 10 GB promotion")
