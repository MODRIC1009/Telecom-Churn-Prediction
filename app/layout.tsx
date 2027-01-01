import "@fontsource-variable/manrope";
import "@fontsource/ibm-plex-sans-arabic/arabic-500.css";
import "./globals.css";
import { Analytics } from "@vercel/analytics/next";
export const metadata = {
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
