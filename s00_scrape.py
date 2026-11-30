import requests
from bs4 import BeautifulSoup
import json
import os

def scrape_sparknotes():
    documents = []
    doc_counter = 1
    
    # Loop through sections 1 to 10 (covering prologue, chapters, etc.)
    for i in range(1, 11):
        url = f"https://www.sparknotes.com/lit/bluesteye/section{i}/"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        
        print(f"Fetching Section {i}: {url}")
        response = requests.get(url, headers=headers)
        
        if response.status_code != 200:
            print(f"Skipping Section {i} (Status: {response.status_code})")
            continue
            
        soup = BeautifulSoup(response.text, 'html.parser')
        container = soup.select_one('div.mainTextContent.main-container')
        
        if not container:
            print(f"Could not find main content container for Section {i}")
            continue
            

        # need new logic to add each full segment as a separate doc 
        # while summary/ analysis, we append to same string and push as one doc.
        # need to keep indication of new paragraph to later split into parent/child chunks
        
        buffered_paras = []
        current_type = "summary" # Default fallback type
        elements = container.find_all(['h2', 'h3', 'p'])

        for el in elements:
            tag_name = el.name
            text = el.get_text(" ", strip=True)
            if not text:
                continue

            if tag_name in ['h2', 'h3']:
                # 1. If we were collecting a summary or analysis, save it now before moving on
                if buffered_paras and current_type in ('summary', 'analysis'):
                    documents.append({
                        "id": f"doc_{doc_counter}",
                        "chapter": f"Chapter {i-1}" if i > 1 else "Prologue",
                        "type": current_type,
                        "text": "\n\n".join(buffered_paras),
                    })
                    #print(documents[-1])  # Debug: print the last added document
                    doc_counter += 1
                    buffered_paras = []

                # 2. Update mode based on the new heading
                header_lower = text.lower()
                if 'summary' in header_lower:
                    current_type = 'summary'
                elif 'analysis' in header_lower:
                    current_type = 'analysis'
                else:
                    current_type = 'other'
                    # Non-summary/analysis headings are added as their own separate doc
                    documents.append({
                        "id": f"doc_{doc_counter}",
                        "chapter": f"Chapter {i-1}" if i > 1 else "Prologue",
                        "type": "other",
                        "text": text,
                    })
                    doc_counter += 1

            elif tag_name == 'p':
                if len(text) <= 60:
                    continue

                if current_type in ('summary', 'analysis'):
                    buffered_paras.append(text)
                else:
                    documents.append({
                        "id": f"doc_{doc_counter}",
                        "chapter": f"Chapter {i-1}" if i > 1 else "Prologue",
                        "type": current_type or "other",
                        "text": text,
                    })
                    doc_counter += 1

        # Don't forget the last summary/analysis at the very end of the page!
        if buffered_paras and current_type in ('summary', 'analysis'):
            documents.append({
                "id": f"doc_{doc_counter}",
                "chapter": f"Chapter {i-1}" if i > 1 else "Prologue",
                "type": current_type,
                "text": "\n\n".join(buffered_paras),
            })
            doc_counter += 1

    # Ensure the data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Save to JSON
    output_path = "data/sparknotes_bluesteye.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=4)
        
    print(f"\nSuccessfully scraped {len(documents)} total paragraphs across 10 sections!")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    scrape_sparknotes()