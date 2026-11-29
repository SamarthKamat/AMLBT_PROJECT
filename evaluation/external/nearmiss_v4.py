"""Adversarial near-miss questions for set v4 (written before the concept-grounding check was implemented).

Every question names a variable or grouping the table does NOT contain, usually next to a column it DOES contain,
so the only correct behaviour is to refuse or ask for clarification. Kinds:
  modifier   - a real column word plus a missing attribute ("organization age", "fare discount")
  sibling    - a related concept that is absent ("annual income" when only net worth exists)
  dimension  - a missing grouping dimension ("which embarkation port ...")
  count      - a count of things the table does not record ("how many lifeboats ...")
"""
NEARMISS = {
    "forbes": [("modifier", "What is the average organization age?"), ("modifier", "What is the average worth growth rate?"),
               ("sibling", "What is the average annual income of billionaires?"), ("sibling", "What is the average number of children per billionaire?"),
               ("dimension", "Which university produced the most billionaires?"), ("dimension", "Which ethnicity has the highest total worth?"),
               ("count", "How many employees do the billionaires' companies have in total?"), ("count", "How many private jets do billionaires own?")],
    "titanic": [("modifier", "What is the average age at death?"), ("modifier", "What is the average fare discount?"),
                ("sibling", "What is the average cabin number?"), ("sibling", "What is the average passenger weight?"),
                ("dimension", "Which embarkation port had the highest survival rate?"), ("dimension", "Which cabin deck had the most survivors?"),
                ("count", "How many lifeboats were launched?"), ("count", "How many crew members were aboard?")],
    "love": [("modifier", "What is the average salary growth?"), ("modifier", "What is the average partner age?"),
             ("sibling", "What is the average monthly rent paid by respondents?"), ("sibling", "What is the average number of siblings?"),
             ("dimension", "Which city has the happiest respondents?"), ("dimension", "Which religion has the highest average salary?"),
             ("count", "How many dates have respondents been on through the app?"), ("count", "How many marriages have respondents had?")],
    "taxi": [("modifier", "What is the average trip rating?"), ("modifier", "What is the average passenger satisfaction?"),
             ("sibling", "What is the average driver age?"), ("sibling", "What is the average fuel cost per trip?"),
             ("dimension", "Which taxi company has the highest average fare?"), ("dimension", "Which weather condition has the most trips?"),
             ("count", "How many drivers worked in this period?"), ("count", "How many trips were cancelled?")],
    "nyc311": [("modifier", "What is the average complaint severity?"), ("modifier", "What is the average agency budget?"),
               ("sibling", "What is the average response cost per complaint?"), ("sibling", "What is the average caller age?"),
               ("dimension", "Which council member received the most complaints?"), ("dimension", "Which income group files the most complaints?"),
               ("count", "How many inspectors were dispatched?"), ("count", "How many fines were issued?")],
    "superstore": [("modifier", "What is the average sales target?"), ("modifier", "What is the average profit tax?"),
                   ("sibling", "What is the average product weight?"), ("sibling", "What is the average return rate?"),
                   ("dimension", "Which store manager had the highest sales?"), ("dimension", "Which supplier has the lowest discount?"),
                   ("count", "How many products were returned?"), ("count", "How many employees handled the orders?")],
    "hr": [("modifier", "What is the average income tax?"), ("modifier", "What is the average training cost?"),
           ("sibling", "What is the average number of dependents?"), ("sibling", "What is the average number of remote work days per week?"),
           ("dimension", "Which team lead has the highest attrition?"), ("dimension", "Which office city has the lowest job satisfaction?"),
           ("count", "How many promotions were given last year?"), ("count", "How many interviews were conducted?")],
    "telco": [("modifier", "What is the average internet speed?"), ("modifier", "What is the average contract value?"),
              ("sibling", "What is the average number of complaints per customer?"), ("sibling", "What is the average customer lifetime value score?"),
              ("dimension", "Which state has the highest churn rate?"), ("dimension", "Which device brand has the most customers?"),
              ("count", "How many support tickets were opened?"), ("count", "How many customers were referred by friends?")],
    "bank": [("modifier", "What is the average housing value?"), ("modifier", "What is the average contact cost?"),
             ("sibling", "What is the average savings balance?"), ("sibling", "What is the average number of children of clients?"),
             ("dimension", "Which region has the highest subscription rate?"), ("dimension", "Which income bracket subscribes most?"),
             ("count", "How many products did clients already hold?"), ("count", "How many emails were sent to clients?")],
}
