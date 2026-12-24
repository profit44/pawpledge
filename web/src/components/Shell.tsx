"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { LangProvider, useLang } from "@/lib/i18n";
import type { ReactNode } from "react";

const NAV = [
  ["/", "nav_home"],
  ["/pledge-paws/", "nav_pledge"],
  ["/photo-coach/", "nav_coach"],
  ["/dashboard/", "nav_dash"],
  ["/benchmarks/", "nav_bench"],
] as const;

function Inner({ children }: { children: ReactNode }) {
  const { lang, setLang, t } = useLang();
  const path = usePathname() || "/";
  const norm = path.endsWith("/") ? path : path + "/";
  return (
    <>
      <div className="sim-banner" role="note">{t("sim_banner")}</div>
      <header className="site-header">
        <div className="container header-row">
          <Link href="/" className="brand" aria-label="PawPledge home">
            <span className="brand-mark" aria-hidden>🐾</span>
            <span>
              <strong>PawPledge</strong>
              <small>{t("brand_tag")}</small>
            </span>
          </Link>
          <div className="lang-toggle" role="group" aria-label="Language / Bahasa">
            <button className={lang === "en" ? "active" : ""} onClick={() => setLang("en")} aria-pressed={lang === "en"}>EN</button>
            <button className={lang === "ms" ? "active" : ""} onClick={() => setLang("ms")} aria-pressed={lang === "ms"}>BM</button>
          </div>
        </div>
        <nav className="container nav" aria-label="Main">
          {NAV.map(([href, key]) => (
            <Link key={href} href={href} className={norm === href ? "active" : ""}>{t(key)}</Link>
          ))}
        </nav>
      </header>
      <main className="container">{children}</main>
      <footer className="site-footer"><div className="container">{t("footer")}</div></footer>
    </>
  );
}

export default function Shell({ children }: { children: ReactNode }) {
  return <LangProvider><Inner>{children}</Inner></LangProvider>;
}
