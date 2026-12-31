import { useState } from "react";
import { markets, Code, codes } from "../lib/catalog";
import { useT, Country, Field, num } from "./common";
const passList: {
  c: Code;
  name: string;
  url: string;
  items: [number, number, number | null][];
}[] = [
  {
    c: "OMN",
    name: "Omantel · Jawazak",
    url: "https://www.omantel.om/en/personal/roaming/jawazak-gcc",
    items: [
      [72, 2.1, 2],
      [168, 4.2, 5],
    ],
  },
  {
    c: "SAU",
    name: "Mobily · GCC",
    url: "https://mobily.com.sa/wps/portal/web/personal/services/details/roaming-and-international/roaming-abroad/gcc-roaming-calls-internet-bundles",
    items: [
      [12, 79.35, null],
      [72, 217.35, null],
      [168, 343.85, null],
      [240, 458.85, null],
    ],
  },
  {
    c: "SAU",
    name: "stc · GCC",
    url: "https://www.stc.com.sa/en/personal/mobile/roaming/roaming-packages.html",
    items: [
      [48, 172.5, null],
      [96, 287.5, null],
      [240, 460, null],
    ],
  },
];
export function Travel() {
  const [home, H] = useState<Code>("SAU"),
    [to, T] = useState<Code>("ARE"),
    [hours, A] = useState(72),
    [data, G] = useState(3),
    [other, P] = useState(0),
    t = useT();
  const rows = passList
    .filter((x) => x.c === home)
    .flatMap((p) =>
      p.items.map(([valid, price, gb]) => ({ ...p, valid, price, gb })),
    )
    .filter((r) => r.valid >= hours && (r.gb === null || r.gb >= data))
    .sort((a, b) => a.price - b.price);
  const unit = markets[home][2];
  return (
    <>
      <div className="grid two">
        <section>
          <h3>{t("GCC trip", "رحلة خليجية")}</h3>
          <div className="grid fields">
            <label>
              {t("Home network market", "السوق الأصلي")}
              <Country
                code={home}
                onChange={(c) => {
                  H(c);
                  P(0);
                  if (c === to) T(home);
                }}
              />
            </label>
            <label>
              {t("Destination", "الوجهة")}
              <select value={to} onChange={(e) => T(e.target.value as Code)}>
                {codes
                  .filter((c) => c !== home)
                  .map((c) => (
                    <option value={c} key={c}>
                      {t(markets[c][0], markets[c][1])}
                    </option>
                  ))}
              </select>
            </label>
            <Field
              title={t("Trip hours", "ساعات الرحلة")}
              value={hours}
              set={A}
              min={1}
              max={2160}
            />
            <Field
              title={t("Data · GB", "البيانات")}
              value={data}
              set={G}
              max={1000}
              step={0.1}
            />
          </div>
        </section>
        <section>
          <h3>{t("Bring your own quote", "أدخل عرضك")}</h3>
          <p>
            {t(
              "Enter a total price for a comparable alternative in your home currency. Include tax and activation.",
              "أدخل السعر الكامل لعرض مماثل بعملة بلدك مع الضريبة والتفعيل.",
            )}
          </p>
          <Field title={unit} value={other} set={P} step={0.001} />
          {other > 0 && (
            <p>
              {num((other * 24) / hours)} {unit} / {t("24 hours", "٢٤ ساعة")}
            </p>
          )}
        </section>
      </div>
      <section>
        <h3>{t("Single passes for this trip", "الباقات الملائمة للرحلة")}</h3>
        <p>
          {t(
            "Sample covers Saudi and Omani lines roaming in the other GCC markets. Only passes covering the full duration and data requirement are shown. Confirm partner networks, fair use, eligibility and prices. Omantel includes 5% VAT here.",
            "تشمل العينة خطوط السعودية وعمان في باقي دول الخليج. تظهر الباقات التي تغطي كامل المدة والبيانات. تحقق من الشبكات الشريكة والاستخدام العادل والأهلية. تشمل أسعار عمانتل ضريبة ٥٪.",
          )}
        </p>
        {rows.length === 0 && (
          <p className="notice">
            {t(
              "No documented pass matches. This does not establish that service is unavailable.",
              "لا توجد باقة مطابقة ضمن العينة. قد تتوفر خيارات أخرى.",
            )}
          </p>
        )}
        {rows.map((r) => (
          <div className="entry" key={r.name + r.valid}>
            <a href={r.url}>{r.name} ↗</a>
            <span>
              {r.valid} {t("hours", "ساعة")}
            </span>
            <span>
              {r.gb === null ? t("Unlimited", "بلا حدود") : r.gb + " GB"}
            </span>
            <b>
              {unit} {num(r.price)}
            </b>
            {other > 0 && (
              <small>
                {t("Saving vs quote", "الوفر مقابل عرضك")} ·{" "}
                {num(other - r.price)} {unit}
              </small>
            )}
          </div>
        ))}
      </section>
    </>
  );
}
