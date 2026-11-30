"""ufw_rules.py - cheap reject rules for LLM-rewritten web text (Ultra-FineWeb-L3 multi_style; 2026-11-30).
A rewrite turns an ad / notice / pseudoscience page into authoritative-sounding prose, so these are rejected by content, not style.
reject_reason(text, lang) -> None (keep) or a short reason."""
import re

LEAK = re.compile(r"(?i)(paraphras\w* of the (provided|given|original|above)|rewritten version of|here is (a|the) (rewritten|paraphrased|revised)|"
                  r"the following is an? [^.\n]{0,60}(paraphrase|rewrite|rewritten)|as an ai\b|original text:|"
                  r"(以下是|下面是|以下为)[^。\n]{0,20}(改写|重写|润色|改编)|改写后的|原文[:：])")
PROMO = {
    "zh": re.compile(r"扫描二维码|扫码|公众号|微信号|关注我们|联系电话|咨询热线|客服电话|热线电话|报名方式|隆重举办|欢迎莅临|优惠|折扣|包邮|加盟|招商|"
                     r"诚邀|敬请关注|点击(下方|链接|阅读原文)|全国统一|免费咨询|官方网站|厂家直销|批发|欢迎来电|订购|价格优惠|立即购买"),
    "en": re.compile(r"(?i)\b(contact us|call us|buy now|order now|shop now|free shipping|discount|coupon|promo code|our (products|services|team|company)|"
                     r"we offer|manufacturer and exporter|for sale|add to cart|subscribe|sign up|click here|visit our|call today|book now|"
                     r"limited time|best price|competitive prices?)\b"),
}
PSEUDO = {
    "zh": re.compile(r"光子能量|算命|八字|运势|开运|招财|转运|塔罗|前世今生|前世疗法|能量振动|宇宙能量|诺查丹玛斯|灵修|通灵|改运|化煞|风水布局|星座运势"),
    "en": re.compile(r"(?i)\b(astrolog\w*|horoscope|tarot|homeopath\w*|psychic|chakra|law of attraction|reiki|numerolog\w*|aura reading|"
                     r"energy healing|crystal healing|spirit guide)\b"),
}
BOILER = {
    "zh": re.compile(r"隐私政策|个人信息|用户协议|免责声明|版权所有|转载请注明"),
    "en": re.compile(r"(?i)\b(privacy policy|terms of (service|use)|cookie policy|all rights reserved|personal information)\b"),
}


def reject_reason(t, lang):
    lang = "zh" if lang == "zh" else "en"
    if LEAK.search(t[:600]) or LEAK.search(t[-300:]):
        return "prompt_leak"
    if PSEUDO[lang].search(t):
        return "pseudo"
    if len(PROMO[lang].findall(t)) >= 2:
        return "promo"
    if len(BOILER[lang].findall(t)) >= 2:
        return "boilerplate"
    return None
