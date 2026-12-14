# URL-Phish dataset provenance

## Official record

- **Dataset title:** URL-Phish: A Feature-Engineered Dataset for Phishing Detection
- **Authors / contributors:** Linh Dam Minh and Hung Tran Cong (names as displayed in the dataset record)
- **Official source:** [Mendeley Data, version 2](https://data.mendeley.com/datasets/65z9twcx3r/2)
- **Version DOI:** [10.17632/65z9twcx3r.2](https://doi.org/10.17632/65z9twcx3r.2)
- **Version and publication date:** Version 2, published 9 March 2026, according to the Mendeley record.
- **License:** CC BY 4.0, according to the Mendeley record. Reuse should retain attribution and comply with the license terms.
- **Related data article:** Dam Minh Linh and Tran Cong Hung, “A feature-engineered dataset of benign and phishing URLs for machine learning and large language models evaluation,” *Data in Brief*, volume 63, article 112162 (2025), [DOI 10.1016/j.dib.2025.112162](https://doi.org/10.1016/j.dib.2025.112162). The article describes the initial dataset release; the local row counts match the later version 2 record, not the article's version 1 counts.

## Collection sources and labels

The version 2 Mendeley record says the benign URLs were collected from trusted sources, including educational (`.edu`), government (`.gov`), and highly ranked domains, using data from the Research Organization Registry (ROR) dataset on Zenodo (DOI [10.5281/zenodo.6347574](https://doi.org/10.5281/zenodo.6347574)). It says phishing URLs came from PhishTank between November 2024 and September 2025.

The dataset defines `label = 0` as benign/legitimate and `label = 1` as phishing. The project loader maps these values to its internal binary convention: 0 = legitimate, 1 = phishing.

## Local file checks

The project file is `data/raw/labeled_urls.csv`. Its 26-column layout and raw class counts match the Mendeley version 2 description: 116,600 rows, with 100,000 label-0 and 16,600 label-1 records. This is a structural/count match, not a cryptographic verification: no source-file checksum was provided with the local file or compared against a deposited checksum.

The official record describes 116,600 unique URLs, while the local file contains 1,369 duplicate URL rows (1,007 distinct URL strings occur more than once). These duplicates are exact repeated records and have no conflicting labels. The existing dataset loader removes exact duplicate rows, leaving 115,231 rows: 98,641 legitimate and 16,590 phishing, before the URL-only trainer excludes parser-rejected URLs.

The local CSV columns are:

`url`, `url_len`, `dom`, `dom_len`, `is_ip`, `tld`, `tld_len`, `subdom_cnt`, `letter_cnt`, `digit_cnt`, `special_cnt`, `eq_cnt`, `qm_cnt`, `amp_cnt`, `dot_cnt`, `dash_cnt`, `under_cnt`, `letter_ratio`, `digit_ratio`, `spec_ratio`, `is_https`, `slash_cnt`, `entropy`, `path_len`, `query_len`, `label`.

The URL-only training pipeline now derives its entire model feature row from the raw `url` field. It does not use the CSV's precomputed feature columns. Rows the static URL parser rejects are excluded from URL-only training and counted in the training report; no URL validation rules are relaxed. A local inspection found 15 such rows, all labeled phishing, rejected because the URL authority contains user-info syntax (`@`), which can make the actual destination ambiguous. These rows are excluded rather than repaired or parsed permissively.

## Split and evaluation limitations

URL-only evaluation uses the project's approximate domain grouping: it groups a hostname by its final two labels, then assigns groups wholly to train or holdout. After duplicate and parser-rejected URL filtering, the training run used 71,749 approximate domain groups. Its 80/20 grouped holdout contained 92,686 training rows (79,334 benign, 13,352 phishing) and 22,530 test rows (19,307 benign, 3,223 phishing), spanning 14,350 groups in the test split. An independent recheck found zero group IDs shared between train and test. This reduces direct overlap under that heuristic, but it is not a public-suffix-aware registrable-domain calculation (for example, it can group `example.co.uk` incorrectly). It also does not provide a time-based split. The holdout metrics therefore describe this dataset and this approximate grouping procedure; they are not a guarantee of future or cross-domain performance.

The labels inherit the source collection's curation and potential selection bias. The phishing and benign populations come from different sources and collection procedures, so models may learn source- or population-specific patterns. The model uses only URL-derived features, not the source's cached feature columns, but evaluation still reflects these source and label limitations.

## Citation

Minh, L. D., & Cong, H. T. (2026). *URL-Phish: A Feature-Engineered Dataset for Phishing Detection* (Version 2). Mendeley Data. https://doi.org/10.17632/65z9twcx3r.2
