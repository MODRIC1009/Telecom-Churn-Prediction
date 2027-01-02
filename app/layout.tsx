import "@fontsource-variable/manrope";
import "@fontsource/ibm-plex-sans-arabic/arabic-500.css";
import "./globals.css";
import "./studio.css";
import "./upgrades.css";
import "./five.css";
import "./six.css";
import "./seven.css";
import "./oracle8.css";
import "./universe85.css";
import "./scientist9.css";
import "./arena95.css";
import "./final10.css";
import { Analytics } from "@vercel/analytics/next";
export const metadata = {
  openGraph: {
    title: "GulfSignal · GCC Telecom Intelligence",
    description:
      "Explore six Gulf markets, audit churn models and simulate retention decisions.",
    images: ["https://gulfsignal.vercel.app/preview.png"],
  },
  manifest: "/site.webmanifest",
  title: "GulfSignal · GCC Telecom Intelligence",
  description:
    "Explore Gulf telecom markets and test customer retention decisions with transparent models.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        {children}
        {process.env.VERCEL_ENV === "production" && <Analytics />}
      </body>
    </html>
  );
}
