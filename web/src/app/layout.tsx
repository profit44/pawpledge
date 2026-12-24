import type { Metadata, Viewport } from "next";
import "./globals.css";
import Shell from "@/components/Shell";

export const metadata: Metadata = {
  title: "PawPledge – Sponsor the pets who wait the longest",
  description: "Browser-ML fundraising for long-waiting shelter pets: calibrated long-wait risk, what-if profile tips, verified daily care logs with anti-bot checks, and photo coaching. All payments simulated.",
  manifest: "/manifest.webmanifest",
  icons: { icon: "/icon.svg" },
};

export const viewport: Viewport = { themeColor: "#0F766E", width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
