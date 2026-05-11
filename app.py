import math

resumes = [
    {"id": "01", "name": "Arjun Sharma", "skills": "Pyhton, Machine Learning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer", "skills": "python, R, statistics, ML, regression, clustering, Power-Bl"}
]

jds = [
    {"id": "JD-1", "company": "Kakao (Seoul)", "role": "ML Engineer", "required": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization", "preferred": "NLP, BERT, Feature Engineering, Statistics"},
    {"id": "JD-2", "company": "Naver (Seongnam)", "role": "Backend Engineer", "required": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes", "preferred": "REST API, CI/CD, Redis"},
    {"id": "JD-3", "company": "Line (Seoul)", "role": "Frontend Engineer", "required": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS", "preferred": "Node.js, GraphQL, Redux, Jest, AWS"}
]

SKILL_ALIASES = {
    "python": "python", "pyhton": "python", "java": "java", "javascript": "javascript", 
    "javascrpit": "javascript", "js": "javascript", "typescript": "typescript", 
    "typescrpit": "typescript", "c++": "cpp", "cpp": "cpp", "r": "r", "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning", 
    "ml": "machine_learning", "sklearn": "machine_learning", "deeplearning": "deep_learning", 
    "deep learning": "deep_learning", "deep-learning": "deep_learning", "tensorflow": "tensorflow", 
    "pytorch": "pytorch", "keras": "keras", "nlp": "nlp", "bert": "bert", "xgboost": "xgboost", 
    "feature engineering": "feature_engineering", "statistics": "statistics", "stats": "statistics", 
    "regression": "regression", "clustering": "clustering", "data-viz": "data_visualization", 
    "data visualization": "data_visualization", "data viz": "data_visualization", 
    "matplotlib": "data_visualization", "tableau": "data_visualization", "power-bi": "data_visualization", 
    "power bi": "data_visualization", "powerbi": "data_visualization", "pandas": "pandas", 
    "numpy": "numpy", "react": "react", "reacts": "react", "reactjs": "react", "vue": "vue", 
    "vue.js": "vue", "vuejs": "vue", "redux": "redux", "tailwind": "tailwind", "html/css": "html_css", 
    "html css": "html_css", "html": "html_css", "css": "html_css", "jest": "jest", "graphql": "graphql", 
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs", "flask": "flask", 
    "spring boot": "spring_boot", "springboot": "spring_boot", "rest api": "rest_api", 
    "rest": "rest_api", "restapi": "rest_api", "microservices": "microservices", "sql": "sql", 
    "mysql": "mysql", "mysq": "mysql", "postgresql": "postgresql", "postgres": "postgresql", 
    "mongodb": "mongodb", "redis": "redis", "docker": "docker", "kubernetes": "kubernetes", 
    "kubernates": "kubernetes", "k8s": "kubernetes", "ci/cd": "ci_cd", "cicd": "ci_cd", 
    "ci cd": "ci_cd", "aws": "aws", "android": "android", "firebase": "firebase", 
    "algorithms": "algorithms", "algoritms": "algorithms", "data structure": "data_structures", 
    "data structures": "data_structures", "competitive programming": "competitive_programming", 
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma"
}

def clean_skills(raw_str):
    """Splits, normalizes, and filters out garbage skills based on the alias map."""
    cleaned = []
    for s in raw_str.split(','):
        token = s.strip().lower()
        if token in SKILL_ALIASES:
            cleaned.append(SKILL_ALIASES[token])
    return cleaned

def prep_data(resumes_data):
    """Deduplicates skills per resume and builds the master sorted vocab."""
    vocab_set = set()
    
    for res in resumes_data:
        # Get clean skills and dedupe while preserving list structure for counting
        norm_skills = clean_skills(res['skills'])
        deduped = []
        for sk in norm_skills:
            if sk not in deduped:
                deduped.append(sk)
                
        res['skills'] = deduped
        vocab_set.update(deduped)
        
    return resumes_data, sorted(list(vocab_set))

def generate_vectors(res_list, jd_list, vocab):
    # Document frequency dictionary
    df = {v: 0 for v in vocab}
    for r in res_list:
        for sk in r['skills']:
            if sk in df:
                df[sk] += 1

    # Resume TF-IDF vectors
    for r in res_list:
        vec = []
        n_skills = len(r['skills'])
        
        for sk in vocab:
            if sk in r['skills']:
                tf = 1.0 / n_skills
                idf = math.log(10.0 / df[sk]) # 10 total resumes, natural log
                vec.append(tf * idf)
            else:
                vec.append(0.0)
        r['vector'] = vec

    # JD binary vectors
    for j in jd_list:
        jd_skills = clean_skills(j['required'] + ", " + j['preferred'])
        j['vector'] = [1 if sk in jd_skills else 0 for sk in vocab]

    return res_list, jd_list

def cos_sim(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    
    # prevent zero division
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)

def run_engine(res_list, jd_list):
    for jd in jd_list:
        jd_vec = jd['vector']
        results = []
        
        for res in res_list:
            score = cos_sim(res['vector'], jd_vec)
            results.append((res['name'], score))
            
        # Sort descending by score, ascending by name for ties
        results.sort(key=lambda x: (-x[1], x[0]))
        
        # Format and print output
        print(jd['id'])
        company_name = jd['company'].split(" (")[0]
        print(f"{company_name} ({jd['role']})")
        
        top3 = results[:3]
        out_str = ", ".join([f"{name} ({score:.2f})" for name, score in top3])
        print(out_str + "\n")

if __name__ == "__main__":
    processed_resumes, master_vocab = prep_data(resumes)
    final_resumes, final_jds = generate_vectors(processed_resumes, jds, master_vocab)
    run_engine(final_resumes, final_jds)