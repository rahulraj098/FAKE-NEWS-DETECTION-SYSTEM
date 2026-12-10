"""
platform_service.py - Media Platform & Broadcaster Reliability Registry
Provides Rotten Tomatoes / IMDb-style credibility ratings, audience trust scores,
bias indicators, and platform identification for news broadcasters, wire services,
and social media channels.
"""

from typing import List, Dict, Optional, Any
import re
from urllib.parse import urlparse

# Curated registry of news platforms, broadcasters, wire services, and social networks
PLATFORMS_DATABASE: List[Dict[str, Any]] = [
    {
        "id": "reuters",
        "name": "Reuters",
        "tagline": "The World's Largest Multimedia News Wire & Financial Service",
        "category": "Wire & Print",
        "tomatometer_score": 98,
        "tomatometer_status": "Certified Credible",
        "audience_score": 95,
        "total_reviews": 18450,
        "factual_rating": "VERY HIGH",
        "bias_rating": "Least Biased / Center",
        "medium": "Global Wire Agency & TV Syndication",
        "aired_on": "Syndicated across 1,000+ TV newsrooms, broadcast studios, and financial terminals worldwide",
        "domains": ["reuters.com", "reuters.tv"],
        "keywords": ["reuters", "thomson reuters"],
        "ownership": "Thomson Reuters Corporation",
        "founded_year": 1851,
        "headquarters": "London, United Kingdom",
        "fact_check_record": "Gold-standard signatory of the International Fact-Checking Network (IFCN). Exceptional corrections transparency and strict dual-sourcing rule.",
        "critic_consensus": "Universally recognized by fact-checkers as a primary source of unbiased, factual reporting with virtually zero sensationalism.",
        "reader_caution": "Factual reporting is top-tier; wire updates are frequently updated in real time as breaking stories develop."
    },
    {
        "id": "ap-news",
        "name": "Associated Press (AP News)",
        "tagline": "Independent Global News Cooperative",
        "category": "Wire & Print",
        "tomatometer_score": 97,
        "tomatometer_status": "Certified Credible",
        "audience_score": 94,
        "total_reviews": 16200,
        "factual_rating": "VERY HIGH",
        "bias_rating": "Least Biased / Center",
        "medium": "News Cooperative & Video Wire Feeds",
        "aired_on": "Daily broadcast feeds for thousands of national and local TV stations across 120+ countries",
        "domains": ["apnews.com", "ap.org"],
        "keywords": ["associated press", "ap news", "ap wire"],
        "ownership": "Non-profit news cooperative owned by member newspapers and broadcasters",
        "founded_year": 1846,
        "headquarters": "New York City, USA",
        "fact_check_record": "Operates the dedicated AP Fact Check bureau. Transparent correction policy and rigorous editorial neutrality.",
        "critic_consensus": "One of the most trusted primary sources globally, adhering strictly to neutral tone and verified eyewitness reporting.",
        "reader_caution": "Unadorned factual reporting designed for newsroom syndication."
    },
    {
        "id": "bbc-news",
        "name": "BBC News",
        "tagline": "British Public Broadcaster & Global World Service",
        "category": "Broadcasters & TV",
        "tomatometer_score": 93,
        "tomatometer_status": "Certified Credible",
        "audience_score": 89,
        "total_reviews": 24100,
        "factual_rating": "HIGH",
        "bias_rating": "Center / Minimal Left-Center",
        "medium": "Television, Radio & Digital Multi-Platform",
        "aired_on": "BBC One, BBC News 24, BBC World News TV, and BBC World Service Radio in 40+ languages",
        "domains": ["bbc.com", "bbc.co.uk"],
        "keywords": ["bbc", "bbc news", "british broadcasting corporation"],
        "ownership": "Public Corporation operating under a Royal Charter funded by UK television licence fees",
        "founded_year": 1922,
        "headquarters": "London, United Kingdom",
        "fact_check_record": "Operates 'BBC Verify' (formerly Reality Check). Rigorous broadcast standards enforced by Ofcom regulator.",
        "critic_consensus": "Authoritative international broadcaster with extensive ground correspondent networks and professional verification teams.",
        "reader_caution": "Opinion segments and regional analysis columns are clearly demarcated from straight news bulletins."
    },
    {
        "id": "the-hindu",
        "name": "The Hindu",
        "tagline": "India's Premier National Newspaper of Record",
        "category": "Wire & Print",
        "tomatometer_score": 91,
        "tomatometer_status": "Certified Credible",
        "audience_score": 88,
        "total_reviews": 11300,
        "factual_rating": "HIGH",
        "bias_rating": "Center / Slight Center-Left",
        "medium": "Print Broadside & Digital Newspaper",
        "aired_on": "National Indian daily distribution and international digital syndication",
        "domains": ["thehindu.com"],
        "keywords": ["the hindu", "thehindu"],
        "ownership": "Kasturi & Sons Ltd (Independent Family Trust)",
        "founded_year": 1878,
        "headquarters": "Chennai, Tamil Nadu, India",
        "fact_check_record": "Internal Ombudsman (Readers' Editor) addressing public complaints and printing transparent page-one corrections.",
        "critic_consensus": "Known for measured editorial tone, rigorous legal and parliamentary coverage, and disciplined sourcing.",
        "reader_caution": "Op-ed columns express diverse viewpoints; primary reporting maintains high journalistic standards."
    },
    {
        "id": "ndtv",
        "name": "NDTV (New Delhi Television)",
        "tagline": "Pioneering Indian Television News Broadcaster",
        "category": "Broadcasters & TV",
        "tomatometer_score": 86,
        "tomatometer_status": "Certified Credible",
        "audience_score": 82,
        "total_reviews": 14700,
        "factual_rating": "HIGH",
        "bias_rating": "Center / Center-Left",
        "medium": "24/7 Cable & Satellite Television",
        "aired_on": "NDTV 24x7, NDTV India (Hindi), NDTV Profit, and YouTube live broadcasts",
        "domains": ["ndtv.com"],
        "keywords": ["ndtv", "new delhi television", "ndtv 24x7", "ndtv india"],
        "ownership": "AMG Media Networks (Adani Group)",
        "founded_year": 1988,
        "headquarters": "New Delhi, India",
        "fact_check_record": "Active participant in election fact-checking syndicates and broadcast compliance oversight.",
        "critic_consensus": "Longstanding television news brand with experienced field anchors and high production values.",
        "reader_caution": "Prime-time panel debates feature partisan guests; factual field reporting remains reliable."
    },
    {
        "id": "india-today",
        "name": "India Today / Aaj Tak",
        "tagline": "Leading Indian Multimedia & Broadcast Network",
        "category": "Broadcasters & TV",
        "tomatometer_score": 84,
        "tomatometer_status": "Certified Credible",
        "audience_score": 80,
        "total_reviews": 12800,
        "factual_rating": "HIGH",
        "bias_rating": "Center / Nationalist Center",
        "medium": "Television Broadcaster & Magazine",
        "aired_on": "India Today TV (English), Aaj Tak (Hindi), and digital mobile streaming",
        "domains": ["indiatoday.in", "aajtak.in"],
        "keywords": ["india today", "aaj tak", "living media"],
        "ownership": "Living Media India Limited",
        "founded_year": 1975,
        "headquarters": "Noida / New Delhi, India",
        "fact_check_record": "Operates the certified 'India Today Fact Check' desk with IFCN accreditation.",
        "critic_consensus": "Broad national reach with robust dedicated fact-checking bureau, though primetime TV debates often employ high-voltage presentation.",
        "reader_caution": "Watch out for sensationalist broadcast chyrons during breaking events."
    },
    {
        "id": "cnn",
        "name": "CNN (Cable News Network)",
        "tagline": "24-Hour International Cable News Broadcaster",
        "category": "Broadcasters & TV",
        "tomatometer_score": 79,
        "tomatometer_status": "Mixed Reliability",
        "audience_score": 68,
        "total_reviews": 29800,
        "factual_rating": "MOSTLY FACTUAL",
        "bias_rating": "Left-Center",
        "medium": "24/7 Cable & Satellite Television Network",
        "aired_on": "CNN US, CNN International, CNN en Español, and CNN Airport Network",
        "domains": ["cnn.com"],
        "keywords": ["cnn", "cable news network", "cnn international"],
        "ownership": "Warner Bros. Discovery",
        "founded_year": 1980,
        "headquarters": "Atlanta, Georgia, USA",
        "fact_check_record": "Employs dedicated Daniel Dale fact-checking team. Straight news reporting is vetted, but punditry carries partisan framing.",
        "critic_consensus": "Strong breaking-news field reporting worldwide, counterbalanced by heavy sensationalism and partisan opinion panels.",
        "reader_caution": "Distinguish between CNN breaking investigative news and evening opinion/commentary panels."
    },
    {
        "id": "fox-news",
        "name": "Fox News",
        "tagline": "American Conservative Cable News Channel",
        "category": "Broadcasters & TV",
        "tomatometer_score": 63,
        "tomatometer_status": "Mixed Reliability",
        "audience_score": 64,
        "total_reviews": 31200,
        "factual_rating": "MIXED",
        "bias_rating": "Right / Conservative",
        "medium": "24/7 Cable Television & Streaming",
        "aired_on": "Fox News Channel, Fox Business Network, and Fox News Radio",
        "domains": ["foxnews.com", "foxbusiness.com"],
        "keywords": ["fox news", "fox news channel", "foxnews"],
        "ownership": "Fox Corporation (Murdoch Family)",
        "founded_year": 1996,
        "headquarters": "New York City, USA",
        "fact_check_record": "Frequently flagged by independent fact-checkers (PolitiFact, FactCheck.org) regarding evening commentary programs.",
        "critic_consensus": "Straight daytime news reporters maintain factual baseline; evening opinion programming exhibits strong ideological bias and cherry-picked narratives.",
        "reader_caution": "Primetime commentary shows (opinion-based) frequently feature controversial, unverified assertions."
    },
    {
        "id": "al-jazeera",
        "name": "Al Jazeera English",
        "tagline": "Global News Channel with Global South Emphasis",
        "category": "Broadcasters & TV",
        "tomatometer_score": 85,
        "tomatometer_status": "Certified Credible",
        "audience_score": 81,
        "total_reviews": 10900,
        "factual_rating": "HIGH",
        "bias_rating": "Center / Independent International",
        "medium": "24/7 Satellite Television & Digital",
        "aired_on": "Al Jazeera English Satellite TV, YouTube Live, and Middle East terrestrial broadcasts",
        "domains": ["aljazeera.com"],
        "keywords": ["al jazeera", "aljazeera"],
        "ownership": "Al Jazeera Media Network (Funded by State of Qatar)",
        "founded_year": 2006,
        "headquarters": "Doha, Qatar",
        "fact_check_record": "Award-winning international investigative units (Fault Lines, 101 East). High factual consistency for non-Qatari geopolitical reporting.",
        "critic_consensus": "High-quality international reporting and in-depth documentaries, with occasional state-funder sensitivities.",
        "reader_caution": "Strong alternative perspective to Western-centric cable news; verify regional Middle-East policy stances."
    },
    {
        "id": "wsj",
        "name": "The Wall Street Journal",
        "tagline": "World's Leading Financial & Investigative Daily",
        "category": "Wire & Print",
        "tomatometer_score": 94,
        "tomatometer_status": "Certified Credible",
        "audience_score": 91,
        "total_reviews": 15600,
        "factual_rating": "VERY HIGH",
        "bias_rating": "Center (News) / Right-Center (Opinion)",
        "medium": "Print Daily & Global Financial Portal",
        "aired_on": "Global financial distribution, Dow Jones Newswires, and digital streaming",
        "domains": ["wsj.com"],
        "keywords": ["wall street journal", "wsj", "dow jones"],
        "ownership": "Dow Jones & Company (News Corp)",
        "founded_year": 1889,
        "headquarters": "New York City, USA",
        "fact_check_record": "Rigorous corporate investigative journalism (e.g. Theranos expose). Clear separation of newsroom and editorial board.",
        "critic_consensus": "The gold standard for corporate, business, and investigative reporting with unmatched journalistic diligence.",
        "reader_caution": "Editorial board opinion columns lean free-market conservative, but newsroom reporting is strictly factual."
    },
    {
        "id": "nyt",
        "name": "The New York Times",
        "tagline": "Pulitzer-Winning American Daily Newspaper of Record",
        "category": "Wire & Print",
        "tomatometer_score": 90,
        "tomatometer_status": "Certified Credible",
        "audience_score": 86,
        "total_reviews": 26800,
        "factual_rating": "HIGH",
        "bias_rating": "Left-Center",
        "medium": "Print Broadside & International Digital Subscription",
        "aired_on": "National US and international digital print distribution, podcasts (The Daily)",
        "domains": ["nytimes.com"],
        "keywords": ["new york times", "the new york times", "nyt"],
        "ownership": "The New York Times Company (Sulzberger Family Trust)",
        "founded_year": 1851,
        "headquarters": "New York City, USA",
        "fact_check_record": "Winner of over 135 Pulitzer Prizes. Publicly logged corrections and dedicated investigative desks.",
        "critic_consensus": "Exceptional investigative power, comprehensive international reporting, with center-left cultural framing in op-eds.",
        "reader_caution": "Distinguish between guest opinion essays and primary investigative reports."
    },
    {
        "id": "whatsapp",
        "name": "WhatsApp Messaging & Forwards",
        "tagline": "Encrypted Peer-to-Peer & Group Messaging Service",
        "category": "Social Media & Messaging",
        "tomatometer_score": 26,
        "tomatometer_status": "Rotten / Questionable",
        "audience_score": 31,
        "total_reviews": 38400,
        "factual_rating": "VERY LOW",
        "bias_rating": "Unregulated / Echo Chambers",
        "medium": "Private Encrypted Messaging Network",
        "aired_on": "Viral forwarded text chains, voice notes, and private community groups",
        "domains": ["whatsapp.com", "chat.whatsapp.com"],
        "keywords": ["whatsapp", "forwarded as received", "whatsapp forward", "whatsapp group"],
        "ownership": "Meta Platforms Inc.",
        "founded_year": 2009,
        "headquarters": "Menlo Park, California, USA",
        "fact_check_record": "Over 65% of rumors debunked by fact-checkers in India and Brazil circulate via WhatsApp forwards without source attribution.",
        "critic_consensus": "Not a news publisher. End-to-end encryption eliminates moderation, making it the single largest vector for viral election and medical hoaxes.",
        "reader_caution": "CRITICAL: Never believe 'Forwarded many times' messages without verifying against verified news outlets."
    },
    {
        "id": "twitter-x",
        "name": "Twitter / X",
        "tagline": "Real-Time Microblogging & Social Media Platform",
        "category": "Social Media & Messaging",
        "tomatometer_score": 44,
        "tomatometer_status": "Rotten / Questionable",
        "audience_score": 52,
        "total_reviews": 42100,
        "factual_rating": "LOW TO MIXED",
        "bias_rating": "Algorithmic Amplification / Unfiltered",
        "medium": "Social Microblogging Feed",
        "aired_on": "Real-time timeline tweets, user spaces, and viral quote-posts",
        "domains": ["twitter.com", "x.com"],
        "keywords": ["twitter", "x.com", "tweet", "breaking on twitter"],
        "ownership": "X Corp (Elon Musk)",
        "founded_year": 2006,
        "headquarters": "San Francisco, California, USA",
        "fact_check_record": "Community Notes provides crowdsourced context, but paid verification badges and algorithm changes frequently amplify unverified breaking rumors.",
        "critic_consensus": "Fastest source for eyewitness breaking footage, but prone to coordinated bot campaigns, deceptive video clippings, and impersonation.",
        "reader_caution": "A blue checkmark now indicates a paid subscriber, NOT identity verification. Always cross-check breaking news."
    },
    {
        "id": "facebook",
        "name": "Facebook & Meta Feeds",
        "tagline": "Global Social Media & Algorithm Newsfeed",
        "category": "Social Media & Messaging",
        "tomatometer_score": 39,
        "tomatometer_status": "Rotten / Questionable",
        "audience_score": 45,
        "total_reviews": 36700,
        "factual_rating": "LOW",
        "bias_rating": "Engagement-Driven Echo Chambers",
        "medium": "Algorithmic Feed & Video Reels",
        "aired_on": "Viral newsfeeds, community groups, and recommended reels",
        "domains": ["facebook.com", "fb.com"],
        "keywords": ["facebook", "meta", "fb news"],
        "ownership": "Meta Platforms Inc.",
        "founded_year": 2004,
        "headquarters": "Menlo Park, California, USA",
        "fact_check_record": "Partners with third-party fact-checkers (AFP, Reuters), but engagement algorithms prioritize emotionally charged, polarizing content.",
        "critic_consensus": "Widespread algorithmic amplification of sensationalized and misleading headlines tailored to user confirmation bias.",
        "reader_caution": "Beware of sponsored pages posing as local news outlets and synthetic AI-generated images."
    },
    {
        "id": "youtube",
        "name": "YouTube News Channels",
        "tagline": "Video Sharing & Streaming Platform",
        "category": "Social Media & Messaging",
        "tomatometer_score": 53,
        "tomatometer_status": "Mixed Reliability",
        "audience_score": 62,
        "total_reviews": 28400,
        "factual_rating": "MIXED",
        "bias_rating": "Channel-Dependent / Algorithm Driven",
        "medium": "User-Generated Video & Live Broadcast Streams",
        "aired_on": "Streaming channels, live news streams, and algorithmic recommendations",
        "domains": ["youtube.com", "youtu.be"],
        "keywords": ["youtube", "youtube video", "youtube news"],
        "ownership": "Alphabet Inc. (Google)",
        "founded_year": 2005,
        "headquarters": "San Bruno, California, USA",
        "fact_check_record": "Displays authoritative news panels during breaking events, but user-generated commentary channels often promote clickbait thumbnails.",
        "critic_consensus": "Official broadcaster channels on YouTube are reliable; independent 'reaction' and conspiracy channels often propagate speculative claims.",
        "reader_caution": "Verify whether the channel is an officially verified news organization or an anonymous creator."
    },
    {
        "id": "the-onion",
        "name": "The Onion",
        "tagline": "America's Finest News Satire Publication",
        "category": "Satire & Parody",
        "tomatometer_score": 99,
        "tomatometer_status": "Certified Satire",
        "audience_score": 96,
        "total_reviews": 17900,
        "factual_rating": "SATIRICAL / PARODY",
        "bias_rating": "Satirical Humor",
        "medium": "Digital Satirical Newspaper & Video Parody",
        "aired_on": "Online satirical publications, video sketches, and social media feeds",
        "domains": ["theonion.com"],
        "keywords": ["the onion", "theonion"],
        "ownership": "Global Tetrahedron",
        "founded_year": 1988,
        "headquarters": "Chicago, Illinois, USA",
        "fact_check_record": "Articles are explicitly fictional comedic parodies designed for cultural satire, not to deceive. Often misunderstood by gullible readers.",
        "critic_consensus": "Master of cultural satire. 100% fictional humor, frequently cited in academic studies on 'r/AteTheOnion' gullibility.",
        "reader_caution": "DO NOT TAKE LITERALLY: All articles are entirely invented parodies and satirical commentaries."
    },
    {
        "id": "infowars",
        "name": "Infowars",
        "tagline": "Controversial Conspiracy Media Outlet",
        "category": "Conspiracy & Clickbait",
        "tomatometer_score": 11,
        "tomatometer_status": "Rotten / Deceptive",
        "audience_score": 19,
        "total_reviews": 21500,
        "factual_rating": "VERY LOW / PSEUDOSCIENCE",
        "bias_rating": "Extreme Right / Conspiracy",
        "medium": "Online Streaming & Web Portal",
        "aired_on": "Web broadcasts, alternative radio syndication, and fringe video platforms",
        "domains": ["infowars.com", "banned.video"],
        "keywords": ["infowars", "alex jones"],
        "ownership": "Free Speech Systems LLC",
        "founded_year": 1999,
        "headquarters": "Austin, Texas, USA",
        "fact_check_record": "Repeatedly found liable in civil court for defamatory conspiracy theories. Extensive record of debunked fabrications.",
        "critic_consensus": "Uniformly classified by journalistic integrity organizations as a purveyor of conspiracy theories, medical misinformation, and hate speech.",
        "reader_caution": "EXTREME CAUTION: Extremely high probability of fabricated claims, unverified health products, and paranoia-driven narratives."
    }
]

# In-memory storage for user-submitted ratings in the active server session
USER_RATINGS_STORE: Dict[str, List[int]] = {}


class PlatformService:
    def __init__(self):
        self.platforms = PLATFORMS_DATABASE

    def get_all_platforms(
        self,
        category: Optional[str] = None,
        min_score: Optional[int] = None,
        query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Filters platforms by category, minimum score, and keyword query."""
        results = []
        q = (query or "").strip().lower()

        for p in self.platforms:
            # Category filter
            if category and category != "ALL" and p["category"].lower() != category.lower():
                continue

            # Minimum Tomatometer score
            if min_score is not None and p["tomatometer_score"] < min_score:
                continue

            # Keyword search
            if q:
                match_name = q in p["name"].lower()
                match_tagline = q in p["tagline"].lower()
                match_category = q in p["category"].lower()
                match_aired = q in p["aired_on"].lower()
                match_keywords = any(q in kw for kw in p.get("keywords", []))
                match_domains = any(q in d for d in p.get("domains", []))
                if not (match_name or match_tagline or match_category or match_aired or match_keywords or match_domains):
                    continue

            # Merge any user ratings submitted in this session
            platform_copy = dict(p)
            session_ratings = USER_RATINGS_STORE.get(p["id"], [])
            if session_ratings:
                all_aud = [p["audience_score"]] * 50 + [int(r * 20) for r in session_ratings]
                platform_copy["audience_score"] = round(sum(all_aud) / len(all_aud))
                platform_copy["total_reviews"] = p["total_reviews"] + len(session_ratings)

            results.append(platform_copy)

        return results

    def get_platform_by_id(self, platform_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single platform by its unique ID or slug."""
        pid = platform_id.lower().strip()
        for p in self.platforms:
            if p["id"] == pid:
                platform_copy = dict(p)
                session_ratings = USER_RATINGS_STORE.get(p["id"], [])
                if session_ratings:
                    all_aud = [p["audience_score"]] * 50 + [int(r * 20) for r in session_ratings]
                    platform_copy["audience_score"] = round(sum(all_aud) / len(all_aud))
                    platform_copy["total_reviews"] = p["total_reviews"] + len(session_ratings)
                return platform_copy
        return None

    def add_user_rating(self, platform_id: str, stars: int, review_text: Optional[str] = None) -> Dict[str, Any]:
        """Submits a user rating (1-5 stars) to a platform."""
        platform = self.get_platform_by_id(platform_id)
        if not platform:
            raise ValueError(f"Platform '{platform_id}' not found.")

        clamped_stars = max(1, min(5, int(stars)))
        if platform_id not in USER_RATINGS_STORE:
            USER_RATINGS_STORE[platform_id] = []
        USER_RATINGS_STORE[platform_id].append(clamped_stars)

        updated = self.get_platform_by_id(platform_id)
        return {
            "status": "success",
            "message": f"Thank you for rating {platform['name']}!",
            "platform_id": platform_id,
            "new_audience_score": updated["audience_score"],
            "total_reviews": updated["total_reviews"]
        }

    def detect_platform_from_text_or_url(self, text: Optional[str] = None, url: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Detects whether an analyzed article text or URL originates from or mentions a known news platform.
        Returns the platform details and Rotten Tomatoes rating badge.
        """
        # 1. First check URL domain if provided
        if url:
            try:
                parsed = urlparse(url)
                netloc = parsed.netloc.lower().replace("www.", "")
                for p in self.platforms:
                    for d in p["domains"]:
                        if d in netloc:
                            return {
                                "matched_by": "url_domain",
                                "matched_value": netloc,
                                "platform": self.get_platform_by_id(p["id"])
                            }
            except Exception:
                pass

        # 2. Check text for platform mentions or keywords
        if text:
            cleaned_text = text.lower()
            # Prioritize specific multi-word keywords first
            for p in self.platforms:
                for kw in sorted(p.get("keywords", []), key=len, reverse=True):
                    # Word boundary search
                    pattern = r'\b' + re.escape(kw) + r'\b'
                    if re.search(pattern, cleaned_text):
                        return {
                            "matched_by": "text_mention",
                            "matched_value": kw,
                            "platform": self.get_platform_by_id(p["id"])
                        }

        return None


# Global singleton instance
platform_service = PlatformService()
