# -------------------------------------------------
# QA Generation from Video Transcription
# Generates question-answer pairs about the video content
# -------------------------------------------------

import os
import json
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def generate_qa_pairs(transcription, num_pairs=10):
    """
    Generates question-answer pairs from video transcription.
    
    Args:
        transcription (str): The full video transcription
        num_pairs (int): Number of QA pairs to generate (default: 10)
    
    Returns:
        list: List of dictionaries with 'question' and 'answer' keys
    """
    if not transcription or len(transcription.strip()) < 20:
        print("⚠️ Transcription too short for QA generation")
        return []
    
    print(f"❓ Generating {num_pairs} QA pairs from transcription...")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at creating comprehensive question-answer pairs from video transcriptions. Generate diverse questions covering main topics, specific details, and key takeaways. Always respond with valid JSON only."
                },
                {
                    "role": "user",
                    "content": f"""Based on this video transcription, generate exactly {num_pairs} question-answer pairs.

TRANSCRIPTION:
{transcription}

Requirements for questions:
1. Cover the main topics and key points
2. Include specific details mentioned in the video
3. Ask about context, purpose, and implications
4. Range from easy factual questions to more complex analytical ones
5. Be clear and specific

Requirements for answers:
1. Base answers ONLY on information in the transcription
2. Be accurate and concise
3. Provide sufficient detail to be useful

Return JSON in this exact format:
{{
  "qa_pairs": [
    {{
      "question": "What is the main topic of the video?",
      "answer": "Detailed answer based on the transcription",
      "difficulty": "easy"
    }},
    {{
      "question": "Another question here",
      "answer": "Another answer here",
      "difficulty": "medium"
    }}
  ]
}}

Generate exactly {num_pairs} diverse question-answer pairs."""
                }
            ],
            max_tokens=1000,
            temperature=0.4,
            response_format={"type": "json_object"}
        )
        
        result_text = response.choices[0].message.content.strip()
        result = json.loads(result_text)
        
        qa_pairs = result.get("qa_pairs", [])
        print(f"✅ Generated {len(qa_pairs)} QA pairs successfully")
        
        return qa_pairs
        
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing JSON response: {e}")
        return []
    except Exception as e:
        print(f"❌ Error generating QA pairs: {e}")
        return []


def validate_qa_pairs(qa_pairs):
    """
    Validates that QA pairs have the required structure.
    
    Args:
        qa_pairs (list): List of QA pair dictionaries
    
    Returns:
        bool: True if all pairs are valid, False otherwise
    """
    if not isinstance(qa_pairs, list):
        return False
    
    if len(qa_pairs) == 0:
        return False
    
    for pair in qa_pairs:
        if not isinstance(pair, dict):
            return False
        
        # Check required fields
        if "question" not in pair or "answer" not in pair:
            return False
        
        # Check that fields are not empty
        if not pair["question"] or not pair["answer"]:
            return False
        
        # Check that fields are strings
        if not isinstance(pair["question"], str) or not isinstance(pair["answer"], str):
            return False
    
    return True


# -------------------------------------------------
# Test the module directly
# -------------------------------------------------
if __name__ == "__main__":
    # Example transcription for testing
    sample_transcription = """
    Welcome to this tutorial on artificial intelligence and machine learning. 
    Today we'll be covering the fundamentals of neural networks and how they work. 
    Neural networks are computational models inspired by the human brain. They 
    consist of layers of interconnected nodes, or neurons. Each connection has 
    a weight that gets adjusted during the training process. The input layer 
    receives data, hidden layers process it, and the output layer produces results. 
    Training uses backpropagation to minimize errors. This technique has 
    revolutionized fields like computer vision and natural language processing.
    We'll also discuss practical applications including image recognition, 
    speech recognition, and autonomous vehicles.
    """
    
    print("=" * 70)
    print("🎯 QA PAIR GENERATION TEST")
    print("=" * 70)
    
    # Generate QA pairs
    qa_pairs = generate_qa_pairs(sample_transcription, num_pairs=5)
    
    # Display results
    print("\n📋 Generated QA Pairs:")
    print(json.dumps(qa_pairs, indent=2))
    
    # Validate
    print(f"\n✅ Validation: {validate_qa_pairs(qa_pairs)}")
    
    print("\n" + "=" * 70)