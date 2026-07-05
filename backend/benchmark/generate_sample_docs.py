"""
Generates a diverse benchmark corpus of 24 documents (mix of PDF, DOCX,
HTML, and scanned/OCR PDFs) covering different topics and lengths, used to
benchmark the three chunking strategies in benchmark_runner.py.

Run: python3 generate_sample_docs.py
"""
import os
import textwrap

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import docx
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sample_docs")
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# 24 topics, each with a title and several paragraphs of body text.
# Content is original explanatory writing (not copied from any source).
# --------------------------------------------------------------------------
DOCUMENTS = [
    {
        "title": "The Fundamentals of Machine Learning",
        "paragraphs": [
            "Machine learning is a subfield of artificial intelligence that enables systems to learn patterns from data rather than relying on explicit rules. Instead of being programmed with step by step instructions, a machine learning model is trained on examples and gradually adjusts its internal parameters to minimize prediction error.",
            "There are three broad categories of machine learning: supervised learning, unsupervised learning, and reinforcement learning. Supervised learning uses labeled examples to teach a model to map inputs to outputs, such as classifying emails as spam or not spam.",
            "Unsupervised learning, by contrast, works with unlabeled data and tries to discover hidden structure, such as grouping customers into segments based on purchasing behavior. Reinforcement learning trains an agent to make sequences of decisions by rewarding desirable outcomes.",
            "Model evaluation is a critical step in any machine learning workflow. Metrics such as accuracy, precision, recall, and F1 score help practitioners understand how well a model generalizes to unseen data, and cross-validation techniques help guard against overfitting.",
            "As machine learning systems are deployed more widely, concerns about fairness, interpretability, and robustness have become central topics of research, prompting the development of new techniques for explainable AI.",
        ],
    },
    {
        "title": "A Brief History of the Internet",
        "paragraphs": [
            "The internet traces its origins to ARPANET, a project funded by the United States Department of Defense in the late 1960s that connected a handful of research computers across the country. This early network demonstrated that data could be reliably transmitted using packet switching.",
            "Throughout the 1970s and 1980s, the development of standardized communication protocols, particularly TCP/IP, allowed disparate networks to interconnect, forming the backbone of what would become the modern internet.",
            "The invention of the World Wide Web by Tim Berners-Lee in 1989 introduced a system of hyperlinked documents that could be accessed through a browser, dramatically simplifying how ordinary users could navigate online information.",
            "The 1990s saw explosive commercial growth as businesses raced to establish an online presence, culminating in the dot-com boom and eventual bust at the turn of the millennium.",
            "Today, the internet underpins nearly every aspect of modern life, from communication and commerce to entertainment and education, and continues to evolve with technologies like cloud computing and mobile connectivity.",
        ],
    },
    {
        "title": "Principles of Sustainable Agriculture",
        "paragraphs": [
            "Sustainable agriculture seeks to meet current food production needs without compromising the ability of future generations to meet their own needs. It balances environmental health, economic profitability, and social equity.",
            "Crop rotation is one of the oldest sustainable farming techniques, helping to break pest cycles, improve soil fertility, and reduce reliance on synthetic fertilizers by alternating the types of crops grown in a given field each season.",
            "Water conservation practices, such as drip irrigation and rainwater harvesting, allow farmers to use water more efficiently, which is especially important in regions facing drought or water scarcity.",
            "Integrated pest management combines biological, cultural, and chemical tools to control pests while minimizing risks to human health and the environment, reducing dependence on broad-spectrum pesticides.",
            "Soil health is central to sustainable agriculture; practices like cover cropping and reduced tillage help maintain organic matter, prevent erosion, and support the microbial life that keeps soil productive over the long term.",
        ],
    },
    {
        "title": "An Introduction to Quantum Computing",
        "paragraphs": [
            "Quantum computing is a novel computational paradigm that leverages the principles of quantum mechanics, such as superposition and entanglement, to process information in fundamentally different ways than classical computers.",
            "Unlike a classical bit, which can be either 0 or 1, a quantum bit or qubit can exist in a superposition of both states simultaneously, allowing quantum computers to explore many possible solutions in parallel.",
            "Entanglement is another key quantum phenomenon, where the state of one qubit becomes correlated with another, even when separated by large distances, enabling powerful forms of parallel computation and communication.",
            "Quantum algorithms, such as Shor's algorithm for factoring large numbers, have the potential to solve certain problems exponentially faster than the best known classical algorithms, with significant implications for cryptography.",
            "Despite rapid progress, practical quantum computers remain limited by qubit stability and error rates, and researchers are actively working on error correction techniques to build more reliable, scalable quantum systems.",
        ],
    },
    {
        "title": "Understanding Financial Markets",
        "paragraphs": [
            "Financial markets are venues where buyers and sellers trade assets such as stocks, bonds, currencies, and commodities. They play a critical role in allocating capital efficiently throughout the economy.",
            "The stock market allows companies to raise capital by issuing shares to investors, who in turn gain partial ownership and the potential to benefit from the company's growth through dividends or price appreciation.",
            "Bond markets function differently: investors lend money to governments or corporations in exchange for periodic interest payments and the return of principal at maturity, making bonds generally lower risk than equities.",
            "Market volatility reflects the degree of price fluctuation over a given period and is often driven by economic data releases, geopolitical events, and shifts in investor sentiment.",
            "Diversification, the practice of spreading investments across different asset classes and sectors, is a foundational risk management strategy that helps reduce the impact of any single investment's poor performance.",
        ],
    },
    {
        "title": "The Science of Sleep",
        "paragraphs": [
            "Sleep is a vital biological process that supports memory consolidation, emotional regulation, and physical restoration. Adults typically require between seven and nine hours of sleep per night for optimal functioning.",
            "Sleep occurs in cycles composed of several stages, including light sleep, deep sleep, and rapid eye movement or REM sleep, each of which serves distinct physiological and cognitive functions.",
            "During deep sleep, the body repairs tissues, builds bone and muscle, and strengthens the immune system, while REM sleep is closely associated with dreaming and the consolidation of emotional memories.",
            "Chronic sleep deprivation has been linked to a wide range of negative health outcomes, including impaired cognitive performance, weakened immune response, weight gain, and increased risk of cardiovascular disease.",
            "Good sleep hygiene, such as maintaining a consistent sleep schedule, limiting screen exposure before bed, and creating a dark and quiet sleeping environment, can significantly improve sleep quality.",
        ],
    },
    {
        "title": "Overview of Renewable Energy Storage",
        "paragraphs": [
            "As renewable energy sources like solar and wind become more prevalent, effective energy storage systems are essential to ensure a stable and reliable power supply despite the intermittent nature of these sources.",
            "Lithium-ion batteries are currently the dominant technology for grid-scale and residential energy storage due to their high energy density, declining costs, and proven reliability across a range of applications.",
            "Pumped hydroelectric storage remains the largest form of energy storage worldwide, using excess electricity to pump water uphill to a reservoir, which can later be released to generate power on demand.",
            "Emerging technologies such as flow batteries and compressed air energy storage offer promising alternatives for long-duration storage, potentially complementing lithium-ion systems in future grid designs.",
            "Effective energy storage not only smooths out supply fluctuations but also enables greater integration of renewables into the grid, reducing reliance on fossil fuel peaker plants during periods of high demand.",
        ],
    },
    {
        "title": "Fundamentals of Nutrition Science",
        "paragraphs": [
            "Nutrition science studies how the food we eat affects health, growth, and disease prevention. A balanced diet provides the macronutrients and micronutrients the body needs to function properly.",
            "Macronutrients, including carbohydrates, proteins, and fats, supply the body with energy and serve as building blocks for tissues, hormones, and other essential molecules.",
            "Micronutrients, such as vitamins and minerals, are required in smaller amounts but play crucial roles in processes like immune function, bone health, and metabolic regulation.",
            "Dietary guidelines generally recommend a diet rich in fruits, vegetables, whole grains, and lean proteins, while limiting added sugars, saturated fats, and highly processed foods.",
            "Personalized nutrition, which tailors dietary recommendations based on an individual's genetics, microbiome, and lifestyle, is an emerging area of research that may reshape how nutritional advice is delivered in the future.",
        ],
    },
    {
        "title": "The Evolution of Urban Transportation",
        "paragraphs": [
            "Urban transportation systems have evolved dramatically over the past two centuries, from horse-drawn carriages to complex networks of subways, buses, and ride-sharing services.",
            "The introduction of the automobile in the early twentieth century reshaped city planning, leading to the construction of highways and the spread of suburban development around major metropolitan areas.",
            "Public transit systems, including buses and rail, remain critical for reducing traffic congestion and emissions, particularly in densely populated cities where private car ownership is less practical.",
            "In recent years, micromobility options such as electric scooters and bike-sharing programs have provided new ways for city dwellers to cover short distances without relying on cars.",
            "Looking ahead, autonomous vehicles and smart traffic management systems promise to further transform urban mobility, potentially reducing accidents and optimizing the flow of traffic across cities.",
        ],
    },
    {
        "title": "Basics of Cybersecurity",
        "paragraphs": [
            "Cybersecurity encompasses the practices, technologies, and processes designed to protect computer systems, networks, and data from unauthorized access, damage, or theft.",
            "Common threats include malware, phishing attacks, and ransomware, each of which exploits different vulnerabilities to compromise systems or extort victims for financial gain.",
            "Strong password practices, multi-factor authentication, and regular software updates are foundational defenses that significantly reduce the risk of successful cyberattacks.",
            "Organizations often implement layered security strategies, known as defense in depth, combining firewalls, intrusion detection systems, and employee training to minimize the attack surface.",
            "As cyber threats continue to evolve, cybersecurity professionals must stay current with emerging attack techniques and continuously adapt their defenses to protect sensitive information.",
        ],
    },
    {
        "title": "Exploring the Human Microbiome",
        "paragraphs": [
            "The human microbiome refers to the trillions of bacteria, viruses, fungi, and other microorganisms that live in and on the human body, particularly within the digestive tract.",
            "These microorganisms play essential roles in digestion, helping to break down complex carbohydrates and synthesize certain vitamins that the human body cannot produce on its own.",
            "The gut microbiome also interacts closely with the immune system, training immune cells to distinguish between harmful pathogens and harmless substances, which helps prevent inappropriate immune responses.",
            "Emerging research suggests a strong connection between the gut microbiome and mental health, sometimes referred to as the gut-brain axis, with implications for conditions like anxiety and depression.",
            "Diet, antibiotics, and lifestyle factors can significantly alter the composition of the microbiome, underscoring the importance of a balanced diet rich in fiber to support microbial diversity.",
        ],
    },
    {
        "title": "The Basics of Blockchain Technology",
        "paragraphs": [
            "Blockchain is a distributed ledger technology that records transactions across a network of computers in a way that makes the data difficult to alter retroactively without consensus from the network.",
            "Each block in a blockchain contains a set of transactions along with a cryptographic hash of the previous block, forming a chain that provides transparency and resistance to tampering.",
            "Cryptocurrencies like Bitcoin were the first major application of blockchain technology, enabling peer-to-peer digital transactions without the need for a central authority such as a bank.",
            "Smart contracts extend blockchain functionality by allowing self-executing agreements to run automatically when predefined conditions are met, opening up applications beyond simple currency transfer.",
            "While blockchain offers benefits such as transparency and decentralization, it also faces challenges including scalability limitations, high energy consumption in some implementations, and regulatory uncertainty.",
        ],
    },
    {
        "title": "Principles of Behavioral Economics",
        "paragraphs": [
            "Behavioral economics combines insights from psychology and economics to explain why people often make decisions that deviate from the predictions of traditional rational choice theory.",
            "One central concept is loss aversion, the tendency for people to feel the pain of a loss more intensely than the pleasure of an equivalent gain, which influences decisions in investing, negotiation, and everyday choices.",
            "Anchoring bias describes how people rely too heavily on the first piece of information encountered when making decisions, even when that information is arbitrary or irrelevant to the decision at hand.",
            "Nudge theory, popularized by researchers in this field, suggests that small changes in how choices are presented can significantly influence behavior without restricting options, such as automatically enrolling employees in retirement savings plans.",
            "These insights have influenced public policy design around the world, with governments increasingly using behavioral principles to encourage healthier, more financially responsible choices.",
        ],
    },
    {
        "title": "The Role of Bees in Ecosystems",
        "paragraphs": [
            "Bees are among the most important pollinators on Earth, responsible for fertilizing a significant portion of the flowering plants that make up natural ecosystems and agricultural crops.",
            "As bees move from flower to flower collecting nectar, they inadvertently transfer pollen, enabling plants to reproduce and produce fruits, seeds, and vegetables that humans and wildlife depend on for food.",
            "It is estimated that roughly one third of the food humans consume relies directly or indirectly on pollination by bees and other insects, making their health critical to global food security.",
            "In recent decades, bee populations have faced significant declines due to habitat loss, pesticide exposure, disease, and climate change, a phenomenon often referred to as colony collapse disorder.",
            "Conservation efforts, including planting pollinator-friendly gardens, reducing pesticide use, and supporting sustainable beekeeping practices, are essential to protecting bee populations and the ecosystems that depend on them.",
        ],
    },
    {
        "title": "Foundations of Public Speaking",
        "paragraphs": [
            "Public speaking is a skill that combines clear organization of ideas with confident delivery to effectively communicate a message to an audience.",
            "A well-structured speech typically follows a clear introduction, body, and conclusion, with the introduction capturing attention, the body developing key points, and the conclusion reinforcing the central message.",
            "Nonverbal communication, including eye contact, posture, and gestures, plays a significant role in how a message is received, often carrying as much weight as the words themselves.",
            "Managing anxiety is a common challenge for public speakers; techniques such as deep breathing, thorough preparation, and practicing in front of a smaller audience can help build confidence over time.",
            "Great speakers also adapt their tone, pacing, and content to suit the needs and expectations of their specific audience, making the message more relevant and engaging.",
        ],
    },
    {
        "title": "How Vaccines Work",
        "paragraphs": [
            "Vaccines work by training the immune system to recognize and fight specific pathogens without causing the disease itself, typically by introducing a harmless component or weakened version of the pathogen.",
            "When the immune system encounters a vaccine, it produces antibodies and memory cells that remain in the body, allowing for a faster and more effective response if the person is later exposed to the actual pathogen.",
            "Herd immunity occurs when a sufficient proportion of a population becomes immune to a disease, either through vaccination or prior infection, reducing the overall spread and protecting those who cannot be vaccinated.",
            "Different types of vaccines exist, including inactivated vaccines, live attenuated vaccines, and newer mRNA vaccines, each using a different mechanism to stimulate an immune response.",
            "Vaccination programs have been instrumental in controlling or eradicating diseases such as smallpox and significantly reducing the incidence of polio, measles, and other infectious diseases worldwide.",
        ],
    },
    {
        "title": "The Basics of Astrophysics",
        "paragraphs": [
            "Astrophysics is the branch of astronomy that applies the laws of physics and chemistry to explain the birth, life, and death of stars, planets, galaxies, and the universe as a whole.",
            "Stars form within vast clouds of gas and dust called nebulae, where gravity gradually pulls matter together until the core becomes dense and hot enough to ignite nuclear fusion.",
            "The life cycle of a star depends largely on its mass; smaller stars like our sun will eventually become white dwarfs, while much more massive stars may end their lives in dramatic supernova explosions.",
            "Black holes, some of the most extreme objects in the universe, form when massive stars collapse under their own gravity, creating a region of spacetime so dense that not even light can escape.",
            "Modern astrophysics increasingly relies on powerful telescopes and space-based observatories to study distant galaxies, exoplanets, and the cosmic microwave background radiation left over from the early universe.",
        ],
    },
    {
        "title": "Understanding Data Privacy",
        "paragraphs": [
            "Data privacy concerns the appropriate handling, processing, and protection of personal information collected by organizations, particularly as digital services increasingly rely on user data.",
            "Regulations such as the General Data Protection Regulation in the European Union have established strict requirements for how companies collect, store, and use personal data, granting individuals greater control over their information.",
            "Data minimization, the principle of collecting only the information necessary for a specific purpose, is a key strategy for reducing privacy risks and limiting exposure in the event of a data breach.",
            "Encryption is a critical tool for protecting sensitive data both in transit and at rest, ensuring that even if data is intercepted or stolen, it remains unreadable without the proper decryption key.",
            "As artificial intelligence systems increasingly rely on large datasets, balancing innovation with responsible data practices has become an important challenge for both companies and regulators.",
        ],
    },
    {
        "title": "The Economics of Housing Markets",
        "paragraphs": [
            "Housing markets are shaped by the interaction of supply and demand, influenced by factors such as population growth, interest rates, construction costs, and local zoning regulations.",
            "When housing supply fails to keep pace with demand, particularly in growing urban areas, prices tend to rise, making affordability a persistent challenge for many prospective homebuyers and renters.",
            "Interest rates set by central banks significantly affect mortgage affordability; lower rates generally reduce monthly payments and can stimulate demand, while higher rates tend to cool the market.",
            "Zoning laws and land use regulations can constrain the supply of new housing by limiting density or requiring lengthy approval processes, contributing to housing shortages in many cities.",
            "Policymakers often debate a range of interventions, from expanding affordable housing programs to reforming zoning laws, in an effort to improve housing accessibility without destabilizing the broader market.",
        ],
    },
    {
        "title": "Principles of Effective Time Management",
        "paragraphs": [
            "Effective time management involves prioritizing tasks, setting clear goals, and allocating time efficiently to maximize productivity while maintaining a healthy work-life balance.",
            "The Eisenhower Matrix is a popular prioritization tool that categorizes tasks based on urgency and importance, helping individuals focus on what truly matters rather than simply reacting to immediate demands.",
            "Time-blocking, the practice of scheduling specific blocks of time for particular tasks or activities, can reduce distractions and improve focus by creating dedicated periods for deep work.",
            "Avoiding multitasking is another important principle, as research consistently shows that switching between tasks reduces overall efficiency and increases the likelihood of errors.",
            "Regularly reviewing and adjusting one's schedule, along with building in buffer time for unexpected interruptions, helps maintain sustainable productivity over the long term.",
        ],
    },
    {
        "title": "The Chemistry of Everyday Cooking",
        "paragraphs": [
            "Cooking is fundamentally an exercise in applied chemistry, where heat, acids, and enzymes transform raw ingredients into flavors and textures that are more digestible and appealing.",
            "The Maillard reaction, which occurs when proteins and sugars are exposed to high heat, is responsible for the browning and complex flavors found in seared meats, toasted bread, and roasted coffee.",
            "Emulsification is the process of combining two liquids that would not normally mix, such as oil and water, using an emulsifying agent like egg yolk to create stable mixtures such as mayonnaise.",
            "Leavening agents, including yeast and baking soda, produce carbon dioxide gas that causes dough to rise, giving bread and baked goods their characteristic light and airy texture.",
            "Understanding the chemistry behind cooking techniques allows chefs and home cooks alike to troubleshoot recipes and adapt methods to achieve consistent, desirable results.",
        ],
    },
    {
        "title": "Introduction to Neural Networks",
        "paragraphs": [
            "Neural networks are computational models inspired by the structure of the human brain, consisting of layers of interconnected nodes, or neurons, that process and transform input data.",
            "Each connection between neurons has an associated weight, which is adjusted during training through a process called backpropagation to minimize the difference between predicted and actual outputs.",
            "Deep learning refers to neural networks with many layers, enabling them to learn increasingly abstract representations of data, which has driven major advances in image recognition, natural language processing, and speech recognition.",
            "Convolutional neural networks are particularly well suited for image-related tasks, using specialized layers that detect spatial patterns such as edges, textures, and shapes.",
            "Despite their impressive capabilities, neural networks require large amounts of training data and computational resources, and their decision-making processes can be difficult to interpret, an ongoing challenge in AI research.",
        ],
    },
    {
        "title": "The Water Cycle Explained",
        "paragraphs": [
            "The water cycle describes the continuous movement of water on, above, and below the surface of the Earth, driven primarily by solar energy and gravity.",
            "Evaporation occurs when heat from the sun causes water in oceans, lakes, and rivers to turn into vapor, rising into the atmosphere where it eventually cools and condenses to form clouds.",
            "Precipitation returns water to the Earth's surface in the form of rain, snow, sleet, or hail, replenishing bodies of water and providing moisture for plants and ecosystems.",
            "Some precipitation infiltrates the ground, replenishing groundwater reserves, while the remainder flows across the land as runoff, eventually making its way back to rivers, lakes, and oceans.",
            "Human activities, such as deforestation and urbanization, can disrupt the natural water cycle by altering infiltration rates and increasing surface runoff, contributing to issues like flooding and reduced groundwater recharge.",
        ],
    },
    {
        "title": "The Rise of Remote Work",
        "paragraphs": [
            "Remote work, once a relatively uncommon arrangement, became widespread following advances in digital communication technology and was further accelerated by the global disruptions of the early 2020s.",
            "Tools such as video conferencing, cloud-based collaboration platforms, and instant messaging have made it possible for distributed teams to coordinate effectively despite being physically separated.",
            "Proponents of remote work point to benefits such as increased flexibility, reduced commuting time, and access to a broader talent pool unconstrained by geographic location.",
            "Critics, however, note challenges including diminished spontaneous collaboration, difficulty maintaining company culture, and the risk of blurred boundaries between work and personal life.",
            "Many organizations have since adopted hybrid models that combine remote and in-office work, attempting to balance flexibility with the benefits of in-person collaboration.",
        ],
    },
    {
        "title": "Fundamentals of Color Theory",
        "paragraphs": [
            "Color theory is the study of how colors interact, combine, and influence human perception, forming a foundational framework used across art, design, and visual communication.",
            "The color wheel organizes colors based on their relationships, distinguishing between primary colors, secondary colors formed by mixing primaries, and complementary colors that sit opposite one another.",
            "Warm colors, such as red, orange, and yellow, tend to evoke energy and excitement, while cool colors, such as blue and green, are often associated with calmness and tranquility.",
            "Contrast and harmony are key considerations in effective design; using complementary colors can create visual interest, while analogous colors positioned near each other on the wheel produce a more cohesive look.",
            "Cultural context also shapes color perception, as the same color can carry different meanings and emotional associations across different societies and traditions.",
        ],
    },
]


ELABORATION_TEMPLATES = [
    "Researchers and practitioners in this area continue to debate the best methods for {topic_lower}, with new studies regularly refining earlier assumptions and challenging conventional wisdom.",
    "From a historical perspective, our understanding of {topic_lower} has changed considerably over the past few decades as new tools and data sources became available.",
    "Real-world case studies illustrate both the opportunities and the limitations that come with applying these ideas about {topic_lower} in practice, often revealing gaps between theory and implementation.",
    "Education and public awareness play an important role in {topic_lower}, since informed individuals and organizations are better equipped to make sound decisions in this area.",
    "Looking to the future, experts expect continued innovation in {topic_lower}, driven by advances in technology, shifting societal priorities, and lessons learned from past successes and failures.",
    "Cross-disciplinary collaboration has proven valuable in advancing {topic_lower}, as insights from adjacent fields often reveal solutions that a single discipline might overlook on its own.",
    "Cost and resource constraints remain a practical concern when addressing {topic_lower}, and stakeholders must often balance ambition with the realities of limited budgets and competing priorities.",
    "Long-term planning is essential for {topic_lower}, since many of the benefits and risks involved only become fully apparent after an extended period of observation and adjustment.",
]


def generate_elaboration(title, count=4):
    topic_lower = title[0].lower() + title[1:]
    extra = []
    for i in range(count):
        template = ELABORATION_TEMPLATES[i % len(ELABORATION_TEMPLATES)]
        extra.append(template.format(topic_lower=topic_lower))
    return extra


def make_body_text(paragraphs):
    return "\n\n".join(paragraphs)


def generate_pdf(title, paragraphs, path):
    doc = SimpleDocTemplate(path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for para in paragraphs:
        story.append(Paragraph(para, styles["BodyText"]))
        story.append(Spacer(1, 8))
    doc.build(story)


def generate_docx(title, paragraphs, path):
    d = docx.Document()
    d.add_heading(title, level=1)
    for i, para in enumerate(paragraphs):
        if i == 1:
            d.add_heading("Details", level=2)
        d.add_paragraph(para)
    d.save(path)


def generate_html(title, paragraphs, path):
    body = "\n".join(f"<p>{p}</p>" for p in paragraphs)
    html = f"""<!DOCTYPE html>
<html><head><title>{title}</title></head>
<body>
<h1>{title}</h1>
{body}
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def generate_scanned_pdf(title, paragraphs, path):
    full_text = title + "\n\n" + "\n\n".join(paragraphs)
    wrapped_lines = []
    for para in full_text.split("\n\n"):
        wrapped_lines.extend(textwrap.wrap(para, width=85))
        wrapped_lines.append("")

    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except Exception:
        font = ImageFont.load_default()

    y = 50
    for line in wrapped_lines:
        if y > 1700:
            break
        draw.text((50, y), line, fill="black", font=font)
        y += 30

    img.save(path, "PDF")


def main():
    format_cycle = ["pdf", "docx", "html", "scanned_pdf"]
    counts = {"pdf": 0, "docx": 0, "html": 0, "scanned_pdf": 0}

    for i, doc_spec in enumerate(DOCUMENTS):
        fmt = format_cycle[i % len(format_cycle)]
        slug = doc_spec["title"].lower().replace(" ", "_").replace(",", "").replace("'", "")
        title = doc_spec["title"]
        paragraphs = doc_spec["paragraphs"] + generate_elaboration(title, count=5)

        if fmt == "pdf":
            path = os.path.join(OUT_DIR, f"{slug}.pdf")
            generate_pdf(title, paragraphs, path)
        elif fmt == "docx":
            path = os.path.join(OUT_DIR, f"{slug}.docx")
            generate_docx(title, paragraphs, path)
        elif fmt == "html":
            path = os.path.join(OUT_DIR, f"{slug}.html")
            generate_html(title, paragraphs, path)
        elif fmt == "scanned_pdf":
            path = os.path.join(OUT_DIR, f"{slug}_scanned.pdf")
            generate_scanned_pdf(title, paragraphs, path)

        counts[fmt] += 1
        print(f"[{fmt:12s}] {os.path.basename(path)}")

    print("\nGenerated document counts:", counts, "total:", sum(counts.values()))


if __name__ == "__main__":
    main()
