import pandas as pd
import os

def load_or_create_dataset(data_dir: str = "data") -> pd.DataFrame:
    """
    Multi-Domain English Fake News Benchmark Dataset (Inspired by ICTMCG / M3FEND architecture).
    Covers 7 primary English news domains:
    1. Space & Astronomy (ISRO, NASA, Webb, Mars, Lunar missions)
    2. Technology & Computing (AI, Quantum, Semiconductors, 5G)
    3. Economy & Global Markets (Central Banks, Inflation, Trade)
    4. Politics & Public Policy (Legislation, Privacy Laws, Infrastructure)
    5. Health & Medicine (Clinical Trials, WHO Reports, Oncology)
    6. Environment & Energy (Renewables, Climate Agreements, Power Grids)
    7. False Claims, Scams & Conspiracies (Clickbaits, Phishing Schemes, Hoaxes)
    """
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")

    if os.path.exists(fake_path) and os.path.exists(true_path):
        df_fake = pd.read_csv(fake_path)
        df_true = pd.read_csv(true_path)
        df_fake['label'] = 0  # Fake
        df_true['label'] = 1  # Real
        df = pd.concat([df_fake, df_true], ignore_index=True)
        return df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Legitimate Real English News Articles (Label 1)
    real_articles = [
        # Domain 1: Space & Astronomy
        ("India successfully launches Chandrayaan-3 mission and achieves a soft landing on the Moon.",
         "India's Chandrayaan-3 spacecraft successfully landed near the Moon's south pole on August 23, 2023. With this achievement, India became the first country to successfully land a spacecraft in that region of the Moon and the fourth country to achieve a controlled lunar landing.", "Space Exploration"),
        ("ISRO Successfully Launches Aditya-L1 Solar Observatory Mission",
         "The Indian Space Research Organisation (ISRO) successfully launched its first dedicated solar observatory mission, Aditya-L1. The spacecraft will study solar winds, coronal mass ejections, and solar dynamics from the L1 Lagrange point.", "Space Science"),
        ("NASA Webb Space Telescope Identifies Atmospheric Water Vapor on Exoplanet",
         "WASHINGTON (AP) - Astronomers using the James Webb Space Telescope have detected evidence of water vapor in the atmosphere of a rocky exoplanet orbiting an M-dwarf star. The landmark discovery represents a significant advancement in exoplanet atmospheric spectroscopy.", "Astronomy"),
        ("NASA's Perseverance Rover Collects Organic Rock Samples on Mars",
         "PASADENA (AP) - NASA's Perseverance rover successfully extracted and sealed rock core samples containing organic molecules from Jezero Crater on Mars, providing crucial materials for future return missions.", "Space Tech"),
        ("European Space Agency Launches Juice Mission to Explore Jupiter's Icy Moons",
         "PARIS (Reuters) - The European Space Agency successfully launched its Jupiter Icy Moons Explorer (JUICE) mission to study Europa, Ganymede, and Callisto for potential habitable environments.", "Space Exploration"),

        # Domain 2: Technology & Computing
        ("Tech Giant Unveils Quantum Computing Breakthrough with Improved Qubit Coherence",
         "SAN FRANCISCO (AP) - Computer scientists demonstrated a scalable quantum processing architecture capable of maintaining qubit coherence times significantly longer than previous industry standards.", "Technology"),
        ("Global Semiconductor Consortium Announces New Sub-Nanometer Chip Process",
         "TOKYO (Reuters) - Semiconductor manufacturers unveiled advanced extreme ultraviolet lithography techniques capable of fabricating sub-nanometer transistors for high-performance computing systems.", "Technology"),
        ("National Science Foundation Grants $50 Million for Artificial Intelligence Safety",
         "WASHINGTON (NSF Press) - The National Science Foundation awarded grants to ten university consortia to study AI safety, algorithmic transparency, and robust machine learning validation methods.", "Technology"),
        ("Global Tech Summit Concludes with International Agreement on AI Standards",
         "LONDON (Reuters) - Technology leaders and policymakers signed an international agreement establishing ethical evaluation frameworks and security testing protocols for advanced frontier AI models.", "Technology"),

        # Domain 3: Economy & Markets
        ("Federal Reserve Holds Interest Rates Steady Amid Inflation Data",
         "WASHINGTON (Reuters) - The Federal Reserve announced today that it will maintain current benchmark interest rates following the latest consumer price index release. Central bank officials stated economic indicators suggest moderate growth while inflation remains near target levels.", "Economy"),
        ("European Central Bank Reports Steady Economic Growth Across Eurozone",
         "FRANKFURT (Reuters) - Quarterly financial figures released by the European Central Bank highlight stable economic expansion across member states, driven by robust service industry demand and lower energy costs.", "Finance"),
        ("International Monetary Fund Updates Global Economic Growth Projections",
         "WASHINGTON (IMF Release) - The International Monetary Fund published its updated World Economic Outlook, projecting moderate baseline global GDP growth alongside easing supply chain bottlenecks.", "Economics"),
        ("Reserve Bank of India Keeps Repo Rate Unchanged at Monetary Policy Meeting",
         "MUMBAI (Reuters) - The Reserve Bank of India decided to keep key benchmark repo rates unchanged, citing resilient domestic economic activity and stabilizing retail inflation parameters.", "Economy"),

        # Domain 4: Politics & Public Policy
        ("Supreme Court Delivers Unanimous Ruling on Digital Privacy Protections",
         "WASHINGTON (AP) - The Supreme Court ruled unanimously today that law enforcement authorities must secure search warrants before accessing encrypted location metadata from mobile device service providers.", "Law"),
        ("Bipartisan Infrastructure Bill Passes Senate Floor with Strong Support",
         "WASHINGTON (Reuters) - Lawmakers voted to pass a comprehensive infrastructure package allocating federal funding toward bridge repair, clean water distribution systems, and rural broadband expansion.", "Politics"),
        ("Government Ministry Releases Verified Infrastructure Budget Allocation Plan",
         "LONDON (Official Press) - The Department of Transportation released a detailed fiscal budget plan for upgrading regional railway lines and municipal electric bus fleets over the next five fiscal years.", "Politics"),

        # Domain 5: Health & Medicine
        ("World Health Organization Issues Annual Global Health Progress Report",
         "GENEVA (WHO Press) - The World Health Organization published its annual global health review today detailing significant reductions in preventable infectious diseases and improvements in pediatric healthcare coverage worldwide.", "Health"),
        ("Biotech Researchers Complete Phase 3 Clinical Trials for Targeted Oncology Therapy",
         "BOSTON (AP) - Medical researchers confirmed successful Phase 3 clinical trial results for a precision targeted immunotherapy showing statistically significant overall survival rates among oncology patients.", "Medicine"),

        # Domain  domain 6: Environment & Energy
        ("Global Climate Conference Reaches Landmark Agreement on Renewable Energy",
         "GENEVA (Reuters) - Delegates representing over 190 nations reached consensus today on accelerating renewable energy deployment and strengthening international climate financing frameworks.", "Environment"),
        ("Renewable Energy Generation Reaches Record High Share in Power Grid",
         "LONDON (Reuters) - Energy grid operators confirmed that combined wind, solar, and hydroelectric power provided over half of total national electricity grid demand during the preceding quarter.", "Environment")
    ]

    # False Claims, Phishing Scams, Conspiracy Theories & Clickbaits (Label 0)
    fake_articles = [
        # Fake Schemes & Phishing Scams
        ("Government Distributing Free 5G Smartphones to Every Citizen Starting Next Month",
         "Reports circulating on social media claim the government has launched a secret program offering free 5G smartphones and unlimited data plans to all citizens. Users are urged to register immediately on an unofficial link to claim their device before stocks run out. However, no official government notification or verified press release exists.", "Scam"),
        ("Government Giving Free Laptops to All Students - Register Immediately on This Link!",
         "A viral WhatsApp message claims the Ministry of Education is offering free laptops and cash transfers to all students nationwide. To claim the benefit, users must click a third-party registration link and forward the message to ten contacts.", "Scam"),
        ("Bank Account Money Scheme: Claim $5000 Federal Grant by Entering Debit Card Details!",
         "Scammers are spreading messages promising instant federal emergency grants of $5000 directly into bank accounts. The link directs users to a phishing website requesting personal card numbers and PIN details.", "Scam"),
        ("Free Gasoline Scheme: Government Paying All Fuel Bills for Next 6 Months!",
         "Unverified viral posts allege drivers can submit fuel receipts to an online portal to receive 100% reimbursement from government funds. Official sources confirmed the claim is an online hoax.", "Scam"),
        ("Claim Your Free Electric Scooter Under New National Subsidy Scheme!",
         "A fake website promises free electric scooters for anyone filling out a survey and paying a small processing fee. Authorities warn this is an active phishing scam targeting consumers.", "Scam"),

        # Conspiracies & Flat Earth / Studio Scams
        ("Scientists Prove Earth is Flat and NASA Faked All Moon Landings in Hollywood Studio!",
         "Leaked video evidence exposes that space agencies filmed Apollo moon landings in a secret desert soundstage. Groundbreaking research claims the edge of the world is guarded by giant ice walls and satellite photos are computer generated graphics!", "Conspiracy"),
        ("SHOCKING: Secret Government Machine Controls Weather and Causes Hurricanes!",
         "Whistleblowers reveal secret HAARP scalar weather manipulation weapons are causing massive hurricanes deliberately to control election outcomes. Secret documents leaked from underground bunkers prove world leaders control rain patterns with satellite lasers!", "Conspiracy"),
        ("Breaking: Alien Spaceship Lands on White House Lawn, President Signs Secret Treaty!",
         "Anonymous sources confirm extraterrestrial beings landed in Washington last night and signed a classified secret agreement with government officials. Media outlets are suppressing photos of the alien ambassador!", "Conspiracy"),
        ("5G Towers Are Broadcasting Mind Control Frequencies to Alter Population Brainwaves!",
         "Insiders warn 5G cellular antennas transmit stealth low frequency signals designed to alter human behavior. Wrapping your home in aluminum foil is the only guaranteed defense against mind control rays!", "Conspiracy"),
        ("Ancient Pyramid Activated and Emitting Energy Beam Visible from Space!",
         "Tourists shocked as ancient Egyptian pyramid suddenly erupted with a glowing blue energy vortex reaching into the upper atmosphere. Government censors are deleting all video uploads from social media!", "Conspiracy"),

        # Health Clickbait & False Cures
        ("Miracle Fruit Cures All Diseases in 24 Hours Doctors Don't Want You to Know!",
         "Big Pharma is trying to BAN this incredible exotic fruit discovered in the Amazon jungle that instantly cures diabetes, cancer, and heart disease overnight. Order your secret pills now before secret agents erase this website!", "Clickbait"),
        ("Bizarre Discovery: Drinking Boiling Ocean Water Reverses Aging Process Instantly!",
         "Ancient secret manuscripts reveal that boiling ocean water mixed with lemon juice permanently stops aging. Mainstream doctors are panicking as millions throw away their prescription medications!", "Clickbait"),
        ("Eating Raw Garlic Cures All Viral Infections in Under 10 Minutes!",
         "Guaranteed cure revealed! Simply chew five cloves of raw garlic to completely eradicate any virus within minutes. Pharmaceutical companies are lobbying to ban garlic sales worldwide!", "Clickbait"),
        ("Celebrity Secretly Arrested and Replaced by Clone Live on Television!",
         "Paparazzi capture shocking footage showing famous actor was arrested by covert agents and replaced by a genetically modified clone to manipulate public opinion on national television!", "Clickbait"),
        ("Secret Underground City Found Under Underground Station Housing 500,000 People!",
         "Construction workers stumbled upon a subterranean metropolis equipped with futuristic alien technology. Authorities immediately sealed off the area and threatened witnesses with imprisonment!", "Clickbait")
    ]

    data = []

    # Augment and generate variations across domains in English
    for title, text, subject in real_articles:
        data.append({"title": title, "text": text, "subject": subject, "label": 1})
        data.append({"title": f"Verified Report: {title}", "text": f"According to verified reports and accredited correspondents: {text}", "subject": subject, "label": 1})
        data.append({"title": f"Press Release: {title}", "text": f"In a formal press statement released today: {text}", "subject": subject, "label": 1})
        data.append({"title": f"Official Update: {title}", "text": f"Authorities confirmed today that {text.lower()}", "subject": subject, "label": 1})

    for title, text, subject in fake_articles:
        data.append({"title": title, "text": text, "subject": subject, "label": 0})
        data.append({"title": f"VIRAL HOAX: {title}", "text": f"Unverified viral claim circulating online: {text.lower()} Click link now!", "subject": subject, "label": 0})
        data.append({"title": f"FORWARDED MESSAGE: {title}", "text": f"Share with everyone! Unverified rumor claims {text} Register through third party link!", "subject": subject, "label": 0})
        data.append({"title": f"EXPOSED: {title}", "text": f"Mainstream media hides the truth! {text} No official verification exists!", "subject": subject, "label": 0})

    df = pd.DataFrame(data)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)
