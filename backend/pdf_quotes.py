"""Read selected public tariff tables. Never output source text or infer missing cells."""
import io
import json
import re
import sys


def column(text, label, count):
    cells = re.findall(re.escape(label) + r" ((?:[\d,.]+ )+)", text)
    if len(cells) != 1:
        raise ValueError("Missing or repeated column")
    numbers = [float(n.replace(",", "")) for n in cells[0].split()]
    if len(numbers) != count:
        raise ValueError("Unexpected column size")
    return numbers


def ooredoo(super_page, data_page):
    main = super_page.split("New Hala Super Recharge Denomination ", 1)[1]
    main = main.split(" Passes (number)", 1)[0] + " "
    # The reviewed page 11 strikes out "10" in the Super 15 cell.
    # Restrict this correction to that exact row and the approved PDF digest.
    main = main.replace("Validity (days) 7 10 28 28 28 28 28 180 ",
                        "Validity (days) 7 28 28 28 28 28 180 ")
    names = [float(n) for n in re.findall(r"Super (\d+)", main)]
    prices = column(main, "Price (QAR)", 7)
    if names != prices:
        raise ValueError("Denominations disagree")
    offers = list(zip(column(main, "Local Data (GB)", 7),
                      column(main, "Local Minutes", 7),
                      column(main, "Allowance Validity (days)", 7), prices, strict=True))
    table = data_page.split("Mobile Local Data Recharge are offered", 1)[1]
    table = table.split("Figure 13", 1)[0]
    offers.extend(zip(column(table, "Allowance (GB)", 11), [0]*11,
                      column(table, "Validity (days)", 11),
                      column(table, "Denomination (QR)", 11), strict=True))
    full = data_page.split("Unlimited Local Data 125 Unlimited Local Data 250 ", 1)
    if len(full) == 2:
        full_table = full[1].split("Figure 14", 1)[0]
        offers.extend(zip(column(full_table, "Local Data Allowance at Full Speed (GB)", 2),
                          [0, 0], column(full_table, "Validity (days)", 2),
                          column(full_table, "Price (QAR)", 2), strict=True))
    return offers


def vodafone(header, data):
    if "Price (QR) Data Validity (Days)" not in header:
        raise ValueError("Data table not found")
    table = data.split("4.3. My Best Offer")[0].removeprefix("Tariff Document: Consumer 5 ")
    rows = []
    while table.strip():
        match = re.match(r"(\d+) (\d+(?:\.\d+)?) ?GB (\d+) ", table)
        if not match:
            raise ValueError("Unexpected recharge row")
        price, gb, days = map(float, match.groups())
        rows.append((gb, 0, days, price))
        table = table[match.end():]
    for m in re.finditer(r"Combo ?\+ ?(\d+) (\d+) (\d+) (MB|GB) - (\d+) Minutes - [^-]{0,40}?(\d+) days", data.replace("Minutes - - ", "Minutes - ")):
        code, price, amount, unit, mins, days = m.groups()
        if code == price:
            rows.append((int(amount)/(1000 if unit == "MB" else 1),
                         int(mins), int(days), int(price)))
    return rows


def tourist(page):
    match = re.search(r"Tourist bundles (\d+)GB (\d+)GB To call local and international "
                      r"(\d+) mins To call local and international (\d+) mins Valid for "
                      r"(\d+) Days AED (\d+) \$\d+ \$\d+ AED (\d+) ", page)
    if not match:
        raise ValueError("Missing tourist bundles")
    a, b, ma, mb, days, pa, pb = map(int, match.groups())
    return [(a, ma, days, pa), (b, mb, days, pb)]


def extract(host, raw):
    from pypdf import PdfReader
    pdf = PdfReader(io.BytesIO(raw))

    def page(n):
        return " ".join(pdf.pages[n-1].extract_text().split())

    if host == "www.ooredoo.qa":
        return ooredoo(page(11), page(16))
    if host == "www.vodafone.qa":
        return vodafone(page(4), page(5))
    if host == "www.du.ae":
        return tourist(page(3))
    raise ValueError("No reviewed parser")


if __name__ == "__main__":
    print(json.dumps(extract(sys.argv[1], sys.stdin.buffer.read()), allow_nan=False))
