import { disclosures, evaluateReports } from "../lib/reports";
import { useT } from "./common";
export function Disclosures() {
  const t = useT(),
    checks = evaluateReports();
  const priorYear = checks.slice(0, 4),
    next = checks[4];
  const mae = (k: "ridge" | "last" | "season") =>
    (priorYear.reduce((s, r) => s + r[k], 0) / priorYear.length).toFixed(3);
  return (
    <section>
      <h3>
        {t(
          "Ooredoo · mobile churn over nine reports",
          "أوريدو · مغادرة مشتركي الهاتف عبر تسعة تقارير",
        )}
      </h3>
      <p>
        {t(
          "Reported percentages for each market. Expand a report link to verify the source. Parentheses show the model estimate made using earlier reports only.",
          "النسب المعلنة لكل سوق. افتح رابط التقرير للتحقق. التقديرات بين قوسين مبنية على التقارير السابقة فقط.",
        )}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>{t("Report", "التقرير")}</th>
              <th>QAT</th>
              <th>KWT</th>
              <th>OMN</th>
            </tr>
          </thead>
          <tbody>
            {disclosures.map(([period, url, values], i) => (
              <tr key={period}>
                <td>
                  <a href={url}>{period} ↗</a>
                </td>
                {values.map((v, j) => (
                  <td key={j}>
                    {v}%{" "}
                    {i >= 4 &&
                      "(" + checks[i - 4].estimate[j].toFixed(2) + "%)"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {t(
          "2025 mean absolute error in percentage points",
          "متوسط الخطأ المطلق لعام ٢٠٢٥ بالنقاط المئوية",
        )}{" "}
        · Ridge {mae("ridge")} · {t("Previous report", "التقرير السابق")}{" "}
        {mae("last")} · {t("Same period last year", "نفس الفترة العام الماضي")}{" "}
        {mae("season")}
      </p>
      <h4>
        {t(
          "Q1 2026 · held-out report",
          "الربع الأول ٢٠٢٦ · اختبار على تقرير لاحق",
        )}
      </h4>
      <p>
        {t(
          "Mean absolute error in percentage points",
          "متوسط الخطأ المطلق بالنقاط المئوية",
        )}{" "}
        · Ridge {next.ridge.toFixed(3)} ·{" "}
        {t("Previous report", "التقرير السابق")} {next.last.toFixed(3)} ·{" "}
        {t("Same period last year", "نفس الفترة العام الماضي")}{" "}
        {next.season.toFixed(3)}
      </p>
      <small>
        {t(
          "Lower is better. Twelve comparisons in 2025 and three in Q1 2026. The last estimates use data through FY 2025. The pooled model learns from successive published rates. Rounded figures and overlapping reporting periods limit interpretation. This measures aggregate disclosure accuracy only.",
          "الأقل أفضل. ١٢ مقارنة في ٢٠٢٥ وثلاث في الربع الأول من ٢٠٢٦. تعتمد التقديرات الأخيرة على بيانات حتى نهاية ٢٠٢٥. يتعلم النموذج من المعدلات المنشورة المتعاقبة. التقريب وتداخل الفترات يحدان من التفسير. القياس يخص دقة توقع المعدلات الإجمالية فقط.",
        )}
      </small>
    </section>
  );
}
