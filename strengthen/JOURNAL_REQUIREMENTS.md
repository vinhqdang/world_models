# Statistics and Computing (Springer, journal 11222): submission requirements

Checked 2026-12-17. Sources:
- Guidelines: https://link.springer.com/journal/11222/submission-guidelines
- Home page: https://link.springer.com/journal/11222
- Fees and publishing model: https://link.springer.com/journal/11222/how-to-publish-with-us
- Updates: https://link.springer.com/journal/11222/updates
- Springer Nature APC waivers: https://www.springernature.com/gp/open-science/policies/journal-policies/apc-waiver-countries
- LaTeX template: https://www.springernature.com/gp/authors/campaigns/latex-author-support

How the pages were read. link.springer.com serves a JavaScript challenge to `curl`, so the pages were read through a
fetch tool that summarises the page and returns short verbatim excerpts. The quotes below were returned as verbatim
(each under 125 characters). Some sentences are therefore cut. **Before submitting, open the guidelines page in a browser
and tick this list against it.** The submission system (submission.nature.com, "Snapp") may ask for items in its own forms
that the public page does not list. Read every screen of the form before uploading.

## 0. Two facts that change the plan

1. **Article processing charge.** The journal is moving to full open access.
   - Home page: "will become a fully open access (OA) on 1 January 2027."
   - Home page: "all submissions received from 1 July 2026 are subject to an article publication charge (APC)", if
     accepted, unless a waiver applies.
   - Fees page: "£2090.00 GBP / $2990.00 USD / €2390.00 EUR". Also: "The APC price will be determined from the date on which
     the article is accepted for publication."
   - The fees page still says the subscription route is chosen after acceptance: "both options will be offered after the
     paper has been accepted." The home-page announcement says submissions from 1 July 2026 are subject to the APC.
     **These two pages conflict. Ask the editorial office before submitting whether a manuscript submitted in
     2026-12/2027 can still be published without an APC.**
   - **Waiver: Viet Nam is not eligible.** It is on neither Springer Nature list: "Low-income locations: full APC
     waiver", or "Lower-middle-income locations with GDP below $200 billion (USD): 50% APC discount". The same page also
     says: "APC waivers are not offered for open access publication in Springer Nature hybrid and transformative titles".
   - Check whether British University Vietnam has a Springer Nature open-access agreement. The fees page has a "Select
     your institution" check.
   - **The author must decide on the roughly US$2,990 cost, or on another venue, before any submission.** This is a
     decision for the user, not for the pipeline.
2. **No Contribution Information Sheet.** The guidelines page does not mention a "Contribution Information Sheet", a
   "significance statement" or "highlights". The CIS that triggered the Machine Learning rejection is specific to that
   journal. This is a negative finding from the public page only. The submission form must still be read screen by
   screen.

## 1. Mandatory items (the page says "must", "required", or that the paper is returned or not considered without it)

| # | Item | Exact quote | Where in our files |
|---|---|---|---|
| M1 | Complete editable source files (LaTeX) at every submission and revision | "Please ensure you provide all relevant editable source files at every submission and revision." / "Failing to submit a complete set of editable source files will result in your article not being considered for review." / "Manuscripts should be submitted in LaTeX." | LaTeX_source.zip with main.tex, .bib/.bbl, all figure files, sn-jnl.cls and the .bst. Test that it compiles from a clean unzip. |
| M2 | Statements and Declarations section, placed before the references | "The following statements should be included under the heading" "Statements and Declarations" / "Please note that submissions that do not include relevant declarations will be returned as incomplete." | Rename the current `\section*{Declarations}` to "Statements and Declarations". |
| M3 | Competing interests | "Competing Interests: Authors are required to disclose financial or non-financial interests" | In the declarations section, and in the submission form. |
| M4 | Author contributions and competing interests entered in the submission interface | "Only the information submitted via the interface will be used in the final published version." | Enter both in the form, identical to the manuscript. |
| M5 | Data availability statement | "All original research must include a data availability statement." / "authors must add a Data Availability Statement to original research articles." | **The current text says "All data are simulator outputs". That is wrong once G2F is used.** Cite G2F by DOI (see DATA_LICENCE.md). |
| M6 | Other declarations listed in the summary of requirements | "Other declarations include Ethics approval, Consent, Data, Material and/or Code availability" | Ethics, consent and consent to publish: "Not applicable". Code availability: repository URL and a version tag/DOI. |
| M7 | Funding information | "All authors are requested to include information regarding sources of funding". The summary page says funding is entered in the submission system. | "This research received no funding." in the declarations and in the form. |
| M8 | Abstract 150-250 words | "Please provide an abstract of 150 to 250 words." | The ML-version abstract is 248 words (rough LaTeX-stripped count): at the limit. The new abstract must stay at or below 250 words. |
| M9 | Keywords 4-6 | The summary gives "4 to 6" keywords. | The ML submission had 6. Keep at most 6. |
| M10 | Title page: corresponding author and e-mail; ORCID if available | "A clear indication and an active e-mail address of the corresponding author" / "If available, the 16-digit ORCID of the author(s)" | Quang-Vinh Dang, vinh.dq4@buv.edu.vn, ORCID 0000-0002-3877-8024, British University Vietnam, Hung Yen. |
| M11 | Not under consideration elsewhere; no simultaneous submission | "not under consideration for publication anywhere else." / "The manuscript should not be submitted to more than one journal for simultaneous consideration." | Machine Learning and IJAR are closed (desk rejections). The page says nothing on declaring earlier rejections. Mention them in the cover letter for transparency. |
| M12 | Permission for previously published material | Authors must obtain permission for previously published figures, tables or text and provide evidence (summary). | Not applicable: all figures are our own. |
| M13 | LLM use documented | "Use of an LLM should be properly documented in the Methods section". Also: "Large Language Models (LLMs), such as ChatGPT, do not currently satisfy our authorship criteria." Copy-editing by AI need not be declared (summary). | The current "Use of generative AI" declaration covers writing support. The page asks for documentation **in the Methods section**. Add one sentence there, or confirm with the office that the declaration suffices. |

## 2. Strongly recommended (not mandatory on the page)

| # | Item | Exact quote / summary |
|---|---|---|
| R1 | Springer Nature LaTeX template, option `[iicol]` | "For LaTeX submissions we encourage authors to use the Springer Nature LaTeX template" / "We recommend using Springer Nature's LaTeX template and choosing the formatting option" "[iicol]". `paper_ml` already uses sn-jnl; switch the class option to `iicol`. |
| R2 | Author contribution statement (CRediT or free text) | "the Publisher recommends authors to include contribution statements in the work" |
| R3 | Code and data support the claims | Data transparency: "all data and materials as well as software application or custom code support their published claims". **No separate code-availability rule and no reproducibility check is stated.** The journal's scope (computational statistics) makes runnable code the expected norm. Deposit an archived release (Zenodo DOI) of the code and scripts. |
| R4 | Repositories, data citation with persistent identifier | Repositories are encouraged; data citations should include a persistent identifier (summary). Cite G2F as DOI 10.25739/tq5e-ak26. |
| R5 | Suggested reviewers | "Authors are welcome to suggest suitable reviewers and/or request the exclusion of certain individuals" / "It is strongly recommended to suggest a mix of reviewers from different countries and different institutions." Prepare 3-5 names with institutional e-mail addresses. |
| R6 | Cover letter | The page mentions a cover letter only for the corresponding author's role ("in a cover letter to the Editor;"). Send one anyway, stating the contribution in three sentences, so the editor sees the significance without a CIS. |
| R7 | ORCID | "Authors are recommended to use their ORCID ID when submitting an article for consideration" |

## 3. Format rules

- References: name-year citations, alphabetical, with DOIs where available. `paper_ml` uses `sn-mathphys-num` (numbered).
  Switch to `sn-mathphys-ay` (author-year).
- Headings: decimal numbering, at most three levels.
- Footnotes must not consist only of a citation.
- Figures: vector (EPS/PDF) with embedded fonts. Captions begin with bold "Fig." and the number and have no trailing
  punctuation. Accessibility: do not rely on colour alone; lettering contrast at least 4.5:1. Figure widths are 84 mm
  or 174 mm.
- Supplementary material: "Supply all supplementary material in standard file formats." / "Submit your material in PDF
  format; .doc or .ppt files are not suitable for long-term viability." Cite it as "Online Resource". Several files may be
  zipped ("It is possible to collect multiple files in a .zip or .gz file.").
- **No page limit and no main-text word limit** are stated. Only the abstract (150-250 words) is limited.
- "The journal does not provide MsWord templates for your manuscript."
- No preprint rule is stated on the page. An arXiv preprint is generally allowed by Springer Nature policy; confirm on the
  editorial-policies page if one is posted.

## 4. Pre-submission checklist (to tick in a browser on the day)

- [ ] Re-read the live guidelines page and the "Transition to fully OA FAQ"; record the date read.
- [ ] Author's decision on the APC (US$2,990) or on another venue. Institutional agreement checked.
- [ ] Manuscript in sn-jnl with `[iicol]`; abstract 150-250 words; 4-6 keywords; title page with ORCID and e-mail.
- [ ] "Statements and Declarations" section: funding, competing interests, ethics (n/a), consent (n/a), data availability
      (G2F DOI + simulators + generated data DOI), code availability (repository + archived DOI), author contribution,
      AI use (also one sentence in Methods).
- [ ] The same competing-interest, contribution and funding answers entered in the submission interface.
- [ ] LaTeX_source.zip compiles from a clean directory with `pdflatex`; all figures included.
- [ ] Supplementary material as PDF ("Online Resource 1"); code archive cited.
- [ ] Cover letter states the contribution, the earlier desk rejections and what changed.
- [ ] 3-5 suggested reviewers from different countries and institutions.
- [ ] Every screen of the Snapp submission form read for journal-specific questionnaires before the final click.
