"""
scraper_service.py - Web article text and metadata extractor
Extracts body text, headline/title, domain, publication date, and metadata from target news URLs.
Equipped with strict Server-Side Request Forgery (SSRF) protection against private IPs,
loopback addresses, internal subnets, cloud metadata endpoints, and redirect-based SSRF.
"""

import ipaddress
import re
import socket
from urllib.parse import urlparse, urljoin
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9"
}

MAX_CONTENT_BYTES = 5 * 1024 * 1024  # 5 MB max response size
DEFAULT_TIMEOUT_SEC = 10

def is_safe_ip(ip_str: str) -> bool:
    """
    Checks if an IP address is a safe, publicly routable address.
    Rejects private, loopback, link-local, multicast, or cloud metadata ranges.
    """
    try:
        ip = ipaddress.ip_address(ip_str)
        if (
            ip.is_private or
            ip.is_loopback or
            ip.is_link_local or
            ip.is_multicast or
            ip.is_reserved or
            ip.is_unspecified
        ):
            return False
            
        # Explicit check for AWS/GCP/Azure link-local metadata 169.254.169.254
        if str(ip).startswith("169.254."):
            return False
            
        return True
    except ValueError:
        return False

def validate_url_and_resolve_host(url: str) -> tuple[str, str]:
    """
    Validates URL scheme, resolves hostname, and verifies that the target is a public IP.
    Returns (cleaned_url, hostname).
    """
    if not url or not isinstance(url, str):
        raise ValueError("URL must be a non-empty string.")

    cleaned_url = url.strip()
    if not re.match(r'^[a-zA-Z]+://', cleaned_url):
        cleaned_url = "https://" + cleaned_url

    parsed = urlparse(cleaned_url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are permitted.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid URL: hostname could not be identified.")

    # Check for localhost / loopback aliases directly
    lower_host = hostname.lower()
    if lower_host in ("localhost", "localhost.localdomain", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Access to localhost / loopback addresses is strictly prohibited for security.")

    # Resolve hostname to IPv4/IPv6 addresses
    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as e:
        raise ValueError(f"DNS resolution failed for host '{hostname}': {e}")

    resolved_ips = {item[4][0] for item in addr_info}
    if not resolved_ips:
        raise ValueError(f"Could not resolve any IP address for '{hostname}'.")

    for ip_str in resolved_ips:
        if not is_safe_ip(ip_str):
            raise ValueError(
                f"Security Restriction: Host '{hostname}' resolves to restricted/internal IP ({ip_str}). Request blocked."
            )

    return cleaned_url, hostname

def safe_fetch_url(url: str) -> str:
    """
    Fetches web page HTML while preventing redirect-based SSRF and limiting payload size.
    """
    current_url, _ = validate_url_and_resolve_host(url)
    max_redirects = 4
    redirect_count = 0

    session = requests.Session()
    session.headers.update(HEADERS)

    while True:
        try:
            # Send request without automatic redirects so we can validate each target hop
            response = session.get(
                current_url,
                allow_redirects=False,
                timeout=DEFAULT_TIMEOUT_SEC,
                stream=True
            )
        except requests.RequestException as e:
            raise ValueError(f"Failed to fetch content from URL: {str(e)}")

        # Handle redirects manually to prevent SSRF hopping
        if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
            redirect_count += 1
            if redirect_count > max_redirects:
                raise ValueError("Too many redirects encountered while fetching article.")

            location = response.headers.get("Location")
            if not location:
                raise ValueError("Redirect response received with no Location header.")

            next_url = urljoin(current_url, location)
            current_url, _ = validate_url_and_resolve_host(next_url)
            continue

        response.raise_for_status()

        # Enforce content-type check
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not any(ct in content_type for ct in ("text/html", "application/xhtml", "text/plain")):
            raise ValueError(f"Unsupported content type: '{content_type}'. Expected HTML webpage.")

        # Read content safely with maximum byte limit
        content = bytearray()
        for chunk in response.iter_content(chunk_size=16384):
            content.extend(chunk)
            if len(content) > MAX_CONTENT_BYTES:
                raise ValueError("Article page content exceeds 5MB limit.")

        encoding = response.encoding or "utf-8"
        try:
            return content.decode(encoding, errors="replace")
        except Exception:
            return content.decode("utf-8", errors="replace")

def extract_article_from_url(url: str) -> dict:
    """
    Scrapes a web page to extract article title, body text, author, publish date, and domain.
    """
    cleaned_url, domain = validate_url_and_resolve_host(url)
    html_content = safe_fetch_url(cleaned_url)

    try:
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove scripts, styles, forms, navigation, header, footer, ads
        for element in soup(["script", "style", "nav", "header", "footer", "aside", "form", "button", "iframe", "noscript"]):
            element.decompose()

        # Extract title
        title = None
        og_title = soup.find("meta", property="og:title") or soup.find("meta", attrs={"name": "twitter:title"})
        if og_title and og_title.get("content"):
            title = og_title["content"].strip()
        elif soup.find('h1'):
            title = soup.find('h1').get_text().strip()
        elif soup.title and soup.title.string:
            title = soup.title.string.strip()

        # Extract author
        author = None
        author_meta = (
            soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)}) or
            soup.find("meta", attrs={"property": re.compile(r"author", re.I)}) or
            soup.find("meta", attrs={"name": re.compile(r"article:author", re.I)})
        )
        if author_meta and author_meta.get("content"):
            author = author_meta["content"].strip()

        # Extract publish date if available
        published_date = None
        date_meta = (
            soup.find("meta", property="article:published_time") or
            soup.find("meta", attrs={"name": re.compile(r"pubdate|publishdate|date", re.I)}) or
            soup.find("time")
        )
        if date_meta:
            published_date = (date_meta.get("content") or date_meta.get("datetime") or date_meta.get_text() or "").strip()

        # Extract main text paragraphs
        paragraphs = soup.find_all('p')
        valid_paragraphs = []
        for p in paragraphs:
            p_text = p.get_text().strip()
            # Ignore short boilerplate strings (less than 25 chars)
            if len(p_text) > 25:
                valid_paragraphs.append(p_text)

        body_text = "\n\n".join(valid_paragraphs)

        # Fallback to general text if paragraph extraction yielded minimal content
        if not body_text or len(body_text.strip()) < 50:
            body_text = soup.get_text(separator=' ', strip=True)
            body_text = re.sub(r'\s+', ' ', body_text)

        if not body_text or len(body_text.strip()) < 30:
            raise ValueError("Could not extract meaningful article content from the specified URL.")

        return {
            "title": title or "Extracted Web Article",
            "author": author or "Unknown Author",
            "published_date": published_date,
            "domain": domain,
            "text": body_text,
            "url": cleaned_url
        }

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error parsing article HTML from URL: {str(e)}")
