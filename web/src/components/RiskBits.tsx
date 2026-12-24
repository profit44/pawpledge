"use client";
import { riskTier } from "@/lib/ml/longWaitEngine";
import { useLang } from "@/lib/i18n";

export function RiskBadge({ p }: { p: number }) {
  const { t } = useLang();
  const tier = riskTier(p);
  return <span className={`badge ${tier}`}>{(p * 100).toFixed(1)}% · {t("tier_" + tier)}</span>;
}

export function RiskMeter({ p }: { p: number }) {
  const tier = riskTier(p);
  return <div className="meter" aria-hidden><span className={tier} style={{ width: `${Math.max(2, Math.min(100, p * 100))}%` }} /></div>;
}
