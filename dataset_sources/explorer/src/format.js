export const sourceLabel = (summary, id) => summary?.sources?.find((source) => source.source_id === id)?.label ?? id;

export const languageLabels = {
  en: "English", de: "Deutsch", ja: "日本語", fr: "Français", es: "Español",
  fi: "Suomi", it: "Italiano", pt: "Português", nl: "Nederlands", no: "Norsk",
  sv: "Svenska", da: "Dansk", pl: "Polski", ru: "Русский", zh: "中文", und: "未标注",
};

export const categoryLabels = {
  novel: "小说", prose_fiction: "散文小说", stage_play: "舞台剧", screenplay: "剧本",
  poetry: "诗歌", other_or_unclassified: "待细分",
  travel_prose: "游览随笔", literary_commentary: "文学评点",
  literary_history: "文学史", title_body_mismatch: "书名与正文不符", corrupted_text: "文本损坏",
};

export const emotionLabels = {
  joy: "喜悦", sadness: "悲伤", anger: "愤怒", fear: "恐惧", surprise: "惊讶",
  tenderness: "温柔", neutral: "平静", unscored: "未评分",
};

export const rightsLabels = {
  release_ready: "可发布", reviewed: "已复核", review_required: "需复核",
  research_only: "仅研究", rights_review_pending: "权利待核",
};

export function compactNumber(value) {
  if (value === null || value === undefined) return "计算中";
  return new Intl.NumberFormat("zh-CN", { notation: value >= 100000 ? "compact" : "standard", maximumFractionDigits: 1 }).format(value);
}

export function fullNumber(value) {
  if (value === null || value === undefined) return "—";
  return new Intl.NumberFormat("zh-CN").format(value);
}

export function dateLabel(value) {
  if (!value) return "未记录";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Shanghai" }).format(date);
}
