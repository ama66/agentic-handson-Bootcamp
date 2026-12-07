"""Chapter 40: order prompts so OpenAI reuses (caches) their shared beginning, and see the cached tokens and the cost.

The bootcamp notebook (prompt_caching.ipynb) as a script: the same cells, in the same order.
Run:  uv run python prompt_caching.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Prompt caching with the OpenAI API
# ======================================================================
print("\n=== Prompt caching with the OpenAI API ===")

# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

import instructor
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional

client = instructor.from_openai(OpenAI())

text = """The morning fog rolled off the harbor at Valenmouth and settled over the old observatory on Kestrel Point. Dr. Ilse Marrow unlocked the dome at six, as she had every day for eleven years, and found a note taped to the brass door in her assistant Tomas Reyes's careful handwriting: 'Check channel four. Something repeated.'

Channel four was the narrow-band receiver her team had borrowed from the University of Tartu, a box of humming electronics that mostly recorded the chatter of passing satellites. Ilse brewed coffee in the cramped control room, pulled the overnight logs, and saw it at once: a pulse at 1420 megahertz, eleven seconds long, followed by silence, followed by the same pulse again. It had repeated forty-one times between midnight and dawn.

Before any of that, there had been the question of the receiver itself. The box from Tartu had arrived in a crate stamped with three customs seals and a handwritten warning in Estonian that Tomas translated, with some uncertainty, as 'do not let the cat sleep on it.' There was no cat. There was, however, a persistent fault in the cooling fan, and for two weeks in January Ilse had driven to the hardware shop in Port Edda every other morning to buy replacement fuses from a shopkeeper named Mrs. Halloran, who began setting them aside without being asked.

Mrs. Halloran was the first person outside the dome to guess that something had happened. She noticed that Ilse had stopped buying fuses and started buying coffee in bulk, and that the young man from the observatory now came down for sandwiches at three in the morning. 'You've found something up there,' she said one day, not as a question. Ilse told her it was probably a satellite. Mrs. Halloran said that in forty years she had never seen anyone lose that much sleep over a satellite.

The data itself lived on a single workstation in the corner of the control room, a machine so old that its keyboard still carried a sticker from the Max Planck Institute in Bonn, where it had spent its first decade. Tomas wrote a pipeline that pulled each night's recordings, stripped out the known satellite passes using public orbital elements, and flagged anything left over. On most nights the pipeline flagged nothing. After the first pulse, it flagged forty-one events every night for a month.

Amara insisted on a protocol before any of them said the word 'artificial' aloud. Every detection had to be confirmed by a second site within twenty-four hours. Every candidate explanation — terrestrial interference, instrument fault, a known spacecraft, a reflection off the Moon — had to be written down, tested, and ruled out in writing. By the end of February the list ran to sixty-three entries, and the shared document had been edited by people in Valenmouth, Accra, Cape Town, San Juan and Sapporo.

She called Professor Amara Osei in Accra before the coffee was finished. Amara had spent two decades cataloguing false alarms — microwave ovens, aircraft radar, a farmer's electric fence in Tasmania — and she listened to Ilse's description with the patience of someone who expected disappointment. 'Send me the raw data,' she said. 'And do not tell anyone yet. Especially not Bernard.'

Bernard Lindqvist ran the observatory's funding committee from an office in Stockholm and believed every unexplained signal was either a grant opportunity or an embarrassment. Ilse did not tell him. Instead she spent the afternoon walking the cliff path to the lighthouse at Gull Rock, turning the numbers over in her head while the wind pulled at her coat.

By the following week, three other observatories had seen it: the dish at Arecibo's successor station in Puerto Rico, a student array outside Cape Town, and a retired engineer named Hiroshi Tanaka who operated a backyard antenna near Sapporo. Each of them recorded the same eleven-second pulse, and each of them, independently, noticed that it was moving — slowly, against the background stars, the way a nearby object moves rather than a distant one.

Tomas built a model of the motion on the whiteboard in the control room. The source was not in another star system. It was inside the orbit of Jupiter, drifting outward along a long ellipse that would carry it past Mars in the spring. 'It is either a probe,' he said, 'or the most consistent piece of space junk anyone has ever seen.' Ilse made him erase the word probe before the cleaning staff arrived.

Amara flew to Valenmouth in March. She brought a suitcase of hard drives and a bottle of palm wine from her brother's farm in Kumasi, and the three of them worked through the nights in the dome, decoding the pulse structure bit by bit. The eleven seconds were not noise. They were a sequence of prime numbers, then a sequence of hydrogen line ratios, then something none of them could read at all.

In April, Bernard found out. He arrived unannounced from Stockholm with two lawyers and a press officer named Clara Duval, who wanted to know whether 'contact' was a word she could put in a headline. Ilse said no. Amara said absolutely not. Tomas, who had not slept properly in six weeks, said it was a word for when someone answers, and nobody had answered yet.

The hardest entry to rule out was the simplest: that someone was playing a joke. Hiroshi Tanaka took this possibility personally. He spent a week driving between amateur radio clubs in Hokkaido, from Otaru to Asahikawa, asking whether anyone had built a transmitter that could fake a moving source at 1420 megahertz. Nobody had. One elderly operator in Obihiro offered him tea and said that if anyone could build such a thing, it would be Hiroshi himself, which Hiroshi chose to take as a compliment.

In Cape Town, the student array was run by a doctoral candidate named Lindiwe Dlamini, who had been planning to spend the year measuring pulsar timing for her thesis. She set the thesis aside without complaint. Her supervisor, an astronomer named Pieter van Rensburg, was less pleased until he saw the data, after which he cancelled a conference trip to Melbourne and slept on a camp bed in the array's control hut for most of March.

Meanwhile, in Stockholm, Bernard Lindqvist had begun to suspect that the Valenmouth budget was being spent on something he had not approved. The coffee orders alone had tripled. He sent an email to Ilse asking, in his careful bureaucratic English, whether there were 'any developments the committee should be made aware of at this time.' Ilse replied that the observatory was making excellent progress on its stated objectives. This was technically true, and it bought her another five weeks.

When the paper was finally submitted, the cover letter was signed in alphabetical order: Dlamini, Duval, Lindqvist, Marrow, Osei, Reyes, Tanaka, van Rensburg, and three engineers from the station in Puerto Rico whose names Clara Duval had to check twice for spelling. Bernard asked to be listed first. Amara reminded him, politely, that the alphabet was older than the funding committee, and the matter was not raised again.

They published in June, in a careful paper with eleven authors from six countries, under the deliberately dull title 'A Periodic Narrow-Band Source on a Heliocentric Orbit.' The reviewers in Geneva took four months. One wrote that the analysis was 'meticulous and unsettling.' Another wrote that it was 'meticulous and almost certainly instrumental error.' Both recommended publication.

The source passed Mars on the ninth of September. On the tenth, the pulses stopped. Hiroshi Tanaka reported the silence first, from his garden in Sapporo, at four in the morning local time; Cape Town confirmed an hour later. Ilse sat alone in the dome at Kestrel Point and listened to the empty channel hiss.

In the village below, nothing changed. The bakery on Harbor Street still opened at seven. The ferry to the island of Ormsay still ran twice a day, weather permitting. Children still walked to the school by the old customs house, and fishermen still argued about the price of mackerel at the market in Port Edda. The world had received a message, or a mistake, and did not yet know which.

Amara went home to Accra and began a second paper on the undecoded section. Tomas took a job at the radio facility in Narrabri, Australia, and sent postcards of kangaroos. Bernard secured a three-year grant from a foundation in Zurich. And every morning at six, Ilse Marrow unlocked the brass door of the dome, checked channel four, and wrote the same note in the log: 'Nothing repeated. Listening.'"""

import tiktoken
len(tiktoken.encoding_for_model("gpt-4o").encode(text))   # gpt-4.1 uses the same o200k encoding

def print_usage_and_cost(raw_response):

    input_price = 3/1000000
    output_price = 12/1000000
    cached_price = 0.75/1000000

    input_tokens = raw_response.usage.prompt_tokens
    output_tokens = raw_response.usage.completion_tokens
    cached_tokens = raw_response.usage.prompt_tokens_details.cached_tokens
    non_cached_tokens = input_tokens - cached_tokens

    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"Cached tokens: {cached_tokens}")
    print(f"Non-cached tokens: {non_cached_tokens}")

    print(f"Output cost: {output_tokens * output_price}")
    print(f"Cached cost: {cached_tokens * cached_price}")
    print(f"Non-cached cost: {non_cached_tokens * input_price}")

# ======================================================================
# 1. Instruction first, text after → prefixes differ, no cache hit between the two prompts
# ======================================================================
print("\n=== 1. Instruction first, text after → prefixes differ, no cache hit between the two prompts ===")

prompt_1 = f"""
Extract names from the following text:

{text}
"""

prompt_2 = f"""
Extract places from the following text:

{text}
"""

class ExtractedNames(BaseModel):
    names: list[str]

class ExtractedPlaces(BaseModel):
    places: list[str]

response_1, raw_response_1 = client.chat.completions.create_with_completion(
    model="gpt-4.1",
    response_model=ExtractedNames,
    messages=[{"role": "system", "content": prompt_1}],
    temperature=0,
)

response_2, raw_response_2 = client.chat.completions.create_with_completion(
    model="gpt-4.1",
    response_model=ExtractedPlaces,
    messages=[{"role": "system", "content": prompt_2}],
    temperature=0,
)

print(raw_response_1.usage)

print(print_usage_and_cost(raw_response_1))

print(print_usage_and_cost(raw_response_2))

# ======================================================================
# 2. Shared text first, instruction at the end → common prefix gets cached
# ======================================================================
print("\n=== 2. Shared text first, instruction at the end → common prefix gets cached ===")

prompt_3_1 = f"""
Following is the text with more than 2000 tokens.
<text>
{text}
</text>

Extract names from the text between <text> and </text> tags.
"""

prompt_4_1 = f"""
Following is the text with more than 2000 tokens.
<text>
{text}
</text>

Extract places from the text between <text> and </text> tags.
"""

response_3_1, raw_response_3_1 = client.chat.completions.create_with_completion(
    model="gpt-4.1",
    response_model=ExtractedNames,
    messages=[{"role": "system", "content": prompt_3_1}],
    temperature=0,
)

response_4_1, raw_response_4_1 = client.chat.completions.create_with_completion(
    model="gpt-4.1",
    response_model=ExtractedPlaces,
    messages=[{"role": "system", "content": prompt_4_1}],
    temperature=0,
)

print(print_usage_and_cost(raw_response_3_1))

print(print_usage_and_cost(raw_response_4_1))

# ======================================================================
# 3. Same response model for both → schema identical, both calls share the cache
# ======================================================================
print("\n=== 3. Same response model for both → schema identical, both calls share the cache ===")

class ExtractionResults(BaseModel):
    names: Optional[list[str]] = None
    places: Optional[list[str]] = None

prompt_5 = f"""
Following is the text with more than 2000 tokens.
<text>
{text}
</text>

Extract names from the text between <text> and </text> tags, leave places as null.
"""

prompt_6 = f"""
Following is the text with more than 2000 tokens.
<text>
{text}
</text>

Extract places from the text between <text> and </text> tags, leave names as null.
"""

response_5, raw_response_5 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractionResults,
        messages=[{"role": "system", "content": prompt_5}],
        temperature=0,
    )

response_6, raw_response_6 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractionResults,
        messages=[{"role": "system", "content": prompt_6}],
        temperature=0,
    )

print(print_usage_and_cost(raw_response_5))

print(print_usage_and_cost(raw_response_6))

# ======================================================================
# 4. Text in the system message, instruction in a user message
# ======================================================================
print("\n=== 4. Text in the system message, instruction in a user message ===")

prompt_7 = f"""
Following is the text with more than 2000 tokens.
<text>
{text}
</text>
"""

response_7, raw_response_7 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractionResults,
        messages=[{"role": "system", "content": prompt_7},
        {"role": "user", "content": "Extract names from the text between <text> and </text> tags, leave places as null."}],
        temperature=0,
    )

response_8, raw_response_8 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractionResults,
        messages=[{"role": "system", "content": prompt_7},
        {"role": "user", "content": "Extract places from the text between <text> and </text> tags, leave names as null."}],
        temperature=0,
    )

print(print_usage_and_cost(raw_response_7))

print(print_usage_and_cost(raw_response_8))

# ======================================================================
# 5. Back to separate response models, with the system/user split
# ======================================================================
print("\n=== 5. Back to separate response models, with the system/user split ===")

response_9, raw_response_9 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractedNames,
        messages=[{"role": "system", "content": prompt_7},
        {"role": "user", "content": "Extract names from the text between <text> and </text> tags."}],
        temperature=0,
    )

response_10, raw_response_10 = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=ExtractedPlaces,
        messages=[{"role": "system", "content": prompt_7},
        {"role": "user", "content": "Extract places from the text between <text> and </text> tags."}],
        temperature=0,
    )

print(print_usage_and_cost(raw_response_9))

print(print_usage_and_cost(raw_response_10))
