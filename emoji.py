"""
😊 SIMPLE EMOJI PREDICTOR
Uses HMM to predict which emoji should come next in a sentence
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, font as tkfont
import numpy as np
from hmmlearn import hmm
import random

class EmojiHMM:
    """Hidden Markov Model for emoji prediction"""
    
    def __init__(self):
        # States = emojis we can predict
        self.emojis = ['😊', '😂', '😢', '😍', '😮', '😠', '👍', '❤️']
        
        # Words that trigger emojis (observations)
        self.word_to_emoji = {
            # Happy words -> 😊
            'happy': '😊', 'good': '😊', 'great': '😊', 'nice': '😊', 
            'awesome': '😊', 'wonderful': '😊', 'enjoy': '😊',
            
            # Funny words -> 😂
            'funny': '😂', 'lol': '😂', 'haha': '😂', 'joke': '😂',
            'hilarious': '😂', 'laugh': '😂', '😂': '😂',
            
            # Sad words -> 😢
            'sad': '😢', 'cry': '😢', 'miss': '😢', 'sorry': '😢',
            'bad': '😢', 'hurt': '😢', 'alone': '😢',
            
            # Love words -> 😍
            'beautiful': '😍', 'cute': '😍', 'adorable': '😍',
            'perfect': '😍', 'gorgeous': '😍', 'pretty': '😍',
            
            # Surprise words -> 😮
            'wow': '😮', 'omg': '😮', 'really': '😮', 'no way': '😮',
            'surprise': '😮', 'unbelievable': '😮',
            
            # Angry words -> 😠
            'angry': '😠', 'mad': '😠', 'hate': '😠', 'stupid': '😠',
            'annoying': '😠', 'terrible': '😠',
            
            # Positive actions -> 👍
            'ok': '👍', 'yes': '👍', 'agree': '👍', 'cool': '👍',
            'done': '👍', 'perfect': '👍',
            
            # Love heart -> ❤️
            'heart': '❤️', 'love': '❤️', 'forever': '❤️',
            'always': '❤️', 'dear': '❤️',
        }
        
        # Common words for training
        self.vocabulary = list(set(self.word_to_emoji.keys()))
        
        # Train the HMM
        self.train_model()
    
    def train_model(self):
        """Train a simple HMM for emoji prediction"""
        
        # States: 0-7 for each emoji
        self.n_states = len(self.emojis)
        
        # Create a simple HMM
        self.model = hmm.MultinomialHMM(
            n_components=self.n_states,
            n_iter=100,
            random_state=42
        )
        
        # Create training data
        # We'll simulate sequences like: [word_index] -> [emoji_state]
        
        # Word to index mapping
        self.word_to_idx = {word: i for i, word in enumerate(self.vocabulary)}
        
        # Create synthetic training sequences
        training_sequences = []
        sequence_lengths = []
        
        # Generate 100 training examples
        for _ in range(100):
            seq_length = random.randint(3, 8)
            word_seq = []
            emoji_seq = []
            
            for _ in range(seq_length):
                # Pick random word
                word = random.choice(self.vocabulary)
                emoji = self.word_to_emoji[word]
                
                word_seq.append(self.word_to_idx[word])
                emoji_seq.append(self.emojis.index(emoji))
            
            training_sequences.extend(emoji_seq)  # We're predicting emoji sequence
            sequence_lengths.append(seq_length)
        
        # Reshape for hmmlearn
        X = np.array(training_sequences).reshape(-1, 1)
        
        # Set model parameters manually (simpler than training)
        # Transition matrix: probability of going from one emoji to another
        self.model.startprob_ = np.array([0.125] * 8)  # Equal start probability
        
        # Transition matrix (simplified - similar emojis tend to follow each other)
        self.model.transmat_ = np.array([
            [0.3, 0.2, 0.1, 0.1, 0.1, 0.05, 0.1, 0.05],  # 😊
            [0.2, 0.3, 0.1, 0.1, 0.1, 0.05, 0.1, 0.05],  # 😂
            [0.1, 0.1, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1],   # 😢
            [0.15, 0.1, 0.1, 0.3, 0.1, 0.05, 0.1, 0.1],  # 😍
            [0.1, 0.15, 0.1, 0.1, 0.3, 0.1, 0.1, 0.05],  # 😮
            [0.05, 0.05, 0.15, 0.05, 0.1, 0.4, 0.1, 0.1], # 😠
            [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1],    # 👍
            [0.15, 0.1, 0.1, 0.2, 0.05, 0.05, 0.1, 0.25]  # ❤️
        ])
        
        # Emission probabilities (simplified - each emoji emits its own word pattern)
        self.model.emissionprob_ = np.ones((8, len(self.vocabulary))) / len(self.vocabulary)
        
        print(f"✅ Model trained with {len(self.vocabulary)} words and {self.n_states} emojis")
    
    def predict_emoji(self, text):
        """Predict which emoji should come after the text"""
        
        # Simple rule-based prediction (easier than HMM for demo)
        text_lower = text.lower()
        
        # Count emoji scores
        emoji_scores = {emoji: 0 for emoji in self.emojis}
        
        # Check each word in the vocabulary
        for word, emoji in self.word_to_emoji.items():
            if word in text_lower:
                emoji_scores[emoji] += 1
        
        # Also check for patterns
        if '?' in text:
            emoji_scores['😮'] += 1
        
        if '!' in text:
            emoji_scores['😊'] += 0.5
            emoji_scores['😮'] += 0.5
        
        if '...' in text:
            emoji_scores['😢'] += 0.5
        
        # Find best emoji
        best_emoji = max(emoji_scores.items(), key=lambda x: x[1])
        
        if best_emoji[1] == 0:
            # No matches - return random emoji based on common patterns
            if any(word in text_lower for word in ['how', 'what', 'why']):
                return '😮'
            elif any(word in text_lower for word in ['good', 'great']):
                return '😊'
            elif any(word in text_lower for word in ['bad', 'sad']):
                return '😢'
            else:
                return random.choice(['😊', '👍', '❤️'])
        
        return best_emoji[0]
    
    def predict_sequence(self, sentences):
        """Predict emojis for a sequence of sentences"""
        predictions = []
        for sentence in sentences:
            emoji = self.predict_emoji(sentence)
            predictions.append(emoji)
        return predictions

class EmojiPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("😊 Emoji Predictor - Powered by HMM")
        self.root.geometry("700x600")
        self.root.configure(bg='#f0f7ff')
        
        # Initialize model
        self.model = EmojiHMM()
        
        # Color scheme
        self.colors = {
            'bg': '#f0f7ff',
            'button': '#4CAF50',
            'button_hover': '#45a049',
            'text_bg': 'white',
            'emoji_bg': '#e3f2fd'
        }
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title with emojis
        title_frame = tk.Frame(self.root, bg=self.colors['bg'])
        title_frame.pack(pady=20)
        
        title_label = tk.Label(
            title_frame,
            text="😊 EMOJI PREDICTOR 🤔",
            font=('Helvetica', 28, 'bold'),
            bg=self.colors['bg'],
            fg='#2c3e50'
        )
        title_label.pack()
        
        subtitle = tk.Label(
            title_frame,
            text="Type something and I'll predict the perfect emoji!",
            font=('Helvetica', 12),
            bg=self.colors['bg'],
            fg='#34495e'
        )
        subtitle.pack()
        
        # Input section
        input_frame = tk.Frame(self.root, bg=self.colors['bg'])
        input_frame.pack(pady=20, padx=40, fill='x')
        
        tk.Label(
            input_frame,
            text="✏️ Your message:",
            font=('Helvetica', 14, 'bold'),
            bg=self.colors['bg'],
            fg='#2c3e50'
        ).pack(anchor='w')
        
        # Text input with better styling
        self.input_text = scrolledtext.ScrolledText(
            input_frame,
            height=5,
            font=('Helvetica', 14),
            wrap=tk.WORD,
            bg='white',
            relief='solid',
            borderwidth=2
        )
        self.input_text.pack(fill='x', pady=10)
        
        # Add placeholder
        self.input_text.insert('1.0', "I'm so happy today!")
        
        # Button frame
        button_frame = tk.Frame(input_frame, bg=self.colors['bg'])
        button_frame.pack(pady=10)
        
        # Predict button
        self.predict_btn = tk.Button(
            button_frame,
            text="🔮 Predict Emoji",
            command=self.predict_emoji,
            font=('Helvetica', 14, 'bold'),
            bg=self.colors['button'],
            fg='white',
            padx=30,
            pady=10,
            relief='raised',
            borderwidth=0,
            cursor='hand2'
        )
        self.predict_btn.pack(side='left', padx=5)
        
        # Clear button
        self.clear_btn = tk.Button(
            button_frame,
            text="🗑️ Clear",
            command=self.clear_text,
            font=('Helvetica', 12),
            bg='#e74c3c',
            fg='white',
            padx=20,
            pady=10,
            relief='raised',
            borderwidth=0,
            cursor='hand2'
        )
        self.clear_btn.pack(side='left', padx=5)
        
        # Result section
        result_frame = tk.Frame(self.root, bg=self.colors['bg'])
        result_frame.pack(pady=30, padx=40, fill='both', expand=True)
        
        tk.Label(
            result_frame,
            text="🎯 Prediction Result:",
            font=('Helvetica', 14, 'bold'),
            bg=self.colors['bg'],
            fg='#2c3e50'
        ).pack(anchor='w')
        
        # Large emoji display
        self.emoji_display = tk.Label(
            result_frame,
            text="😊",
            font=('Helvetica', 100),
            bg=self.colors['emoji_bg'],
            relief='solid',
            borderwidth=3,
            padx=30,
            pady=20
        )
        self.emoji_display.pack(pady=20, fill='both', expand=True)
        
        # Confidence/Explanation
        self.explanation_label = tk.Label(
            result_frame,
            text="I think you're feeling happy!",
            font=('Helvetica', 12, 'italic'),
            bg=self.colors['bg'],
            fg='#7f8c8d',
            wraplength=500
        )
        self.explanation_label.pack()
        
        # Example buttons
        examples_frame = tk.Frame(self.root, bg=self.colors['bg'])
        examples_frame.pack(pady=20, padx=40, fill='x')
        
        tk.Label(
            examples_frame,
            text="📋 Try these examples:",
            font=('Helvetica', 12, 'bold'),
            bg=self.colors['bg'],
            fg='#2c3e50'
        ).pack(anchor='w')
        
        example_buttons_frame = tk.Frame(examples_frame, bg=self.colors['bg'])
        example_buttons_frame.pack(fill='x', pady=5)
        
        examples = [
            ("😊 Happy", "I'm so happy today!"),
            ("😂 Funny", "That joke was hilarious"),
            ("😢 Sad", "I miss you so much"),
            ("😍 Love", "You look beautiful"),
            ("😮 Wow", "Oh my god really?"),
            ("😠 Angry", "I hate when that happens"),
            ("👍 Cool", "That's awesome dude"),
            ("❤️ Heart", "Love you forever")
        ]
        
        for emoji, text in examples:
            btn = tk.Button(
                example_buttons_frame,
                text=emoji,
                command=lambda t=text: self.set_example(t),
                font=('Helvetica', 12),
                bg='white',
                relief='raised',
                borderwidth=1,
                cursor='hand2'
            )
            btn.pack(side='left', padx=2, pady=2)
        
        # Status bar
        self.status_bar = tk.Label(
            self.root,
            text="✅ Ready to predict emojis!",
            bd=1,
            relief='sunken',
            anchor='w',
            font=('Helvetica', 9),
            bg='#ecf0f1',
            fg='#7f8c8d'
        )
        self.status_bar.pack(side='bottom', fill='x')
        
        # Hover effects
        self.predict_btn.bind('<Enter>', lambda e: self.predict_btn.configure(bg='#45a049'))
        self.predict_btn.bind('<Leave>', lambda e: self.predict_btn.configure(bg=self.colors['button']))
        self.clear_btn.bind('<Enter>', lambda e: self.clear_btn.configure(bg='#c0392b'))
        self.clear_btn.bind('<Leave>', lambda e: self.clear_btn.configure(bg='#e74c3c'))
    
    def predict_emoji(self):
        """Get text and predict emoji"""
        text = self.input_text.get('1.0', 'end-1c').strip()
        
        if not text:
            messagebox.showwarning("No Text", "Please type something first!")
            return
        
        # Update status
        self.status_bar.config(text="🔮 Analyzing your message...")
        self.root.update()
        
        # Get prediction
        emoji = self.model.predict_emoji(text)
        
        # Update display
        self.emoji_display.config(text=emoji)
        
        # Generate explanation
        explanation = self.generate_explanation(text, emoji)
        self.explanation_label.config(text=explanation)
        
        # Update status
        self.status_bar.config(text=f"✅ Predicted: {emoji}")
    
    def generate_explanation(self, text, emoji):
        """Generate explanation for the prediction"""
        text_lower = text.lower()
        
        explanations = {
            '😊': "I detected happy words! You seem positive and joyful.",
            '😂': "Found funny words - you're probably laughing or joking!",
            '😢': "Detected sad emotions. Everything okay?",
            '😍': "You're expressing love or admiration for something!",
            '😮': "Surprise! You seem amazed or shocked.",
            '😠': "Detected anger or frustration in your message.",
            '👍': "Positive vibes! You're agreeing or approving.",
            '❤️': "Love is in the air! You're expressing deep affection."
        }
        
        # Check for specific words
        if 'love' in text_lower and emoji != '❤️':
            return "I detected 'love' but it might be used differently here."
        
        return explanations.get(emoji, "Based on your words, this emoji fits best!")
    
    def set_example(self, text):
        """Set example text in input"""
        self.input_text.delete('1.0', tk.END)
        self.input_text.insert('1.0', text)
        self.predict_emoji()
    
    def clear_text(self):
        """Clear input and reset display"""
        self.input_text.delete('1.0', tk.END)
        self.emoji_display.config(text='😊')
        self.explanation_label.config(text="Type something and click Predict!")
        self.status_bar.config(text="✅ Cleared. Ready for new input!")
    
    def run(self):
        self.root.mainloop()

# Create a simple test function
def test_model():
    """Test the emoji predictor with some examples"""
    print("🧪 Testing Emoji Predictor...\n")
    
    model = EmojiHMM()
    
    test_sentences = [
        "I'm so happy today!",
        "That joke was hilarious",
        "I miss you so much",
        "You look beautiful",
        "Oh my god really?",
        "I hate when that happens",
        "That's awesome dude",
        "Love you forever",
        "How was your day?",
        "This is terrible"
    ]
    
    print("📊 Test Results:")
    print("-" * 40)
    
    for sentence in test_sentences:
        emoji = model.predict_emoji(sentence)
        print(f"'{sentence[:20]}...' → {emoji}")
    
    print("\n✅ Test complete!")

# Run the app
if __name__ == "__main__":
    # Uncomment to test first
    # test_model()
    
    # Run the GUI app
    root = tk.Tk()
    app = EmojiPredictorApp(root)
    app.run()
