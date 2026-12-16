# app/agents/verifier_agent.py
"""
VerifierAgent - Verifies generated answers against retrieved sources

Performs:
1. Claim extraction from generated answer
2. Fact-checking against source documents
3. Hallucination detection
4. Confidence scoring
"""
import logging
from typing import List, Dict, Any, Tuple
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VerifierAgent:
    """
    Verifies generated answers for factual accuracy
    
    Checks:
    - Are claims supported by retrieved documents?
    - Is the answer hallucinating information?
    - What's the confidence level?
    """
    
    def __init__(self, use_llm: bool = False, llm_model=None):
        """
        Initialize VerifierAgent
        
        Args:
            use_llm: Use LLM for advanced claim extraction (slower but better)
            llm_model: Optional LLM for claim extraction (if use_llm=True)
        """
        self.use_llm = use_llm
        self.llm_model = llm_model
        
        logger.info("Initialized VerifierAgent")
        logger.info(f"  - LLM-based verification: {use_llm}")
    
    def verify(
        self,
        query: str,
        generated_answer: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Verify generated answer against retrieved documents
        
        Args:
            query: Original query
            generated_answer: Generated answer to verify
            retrieved_docs: Source documents used for generation
            
        Returns:
            Dict with verification results:
            - supported_claims: List of supported claims
            - unsupported_claims: List of unsupported claims
            - confidence: Overall confidence score (0-1)
            - is_hallucinating: Boolean flag
            - issues: List of detected issues
        """
        logger.info("Verifying generated answer...")
        
        # Extract claims from generated answer
        claims = self._extract_claims(generated_answer)
        logger.info(f"  - Extracted {len(claims)} claims")
        
        # Build source text for comparison
        source_text = self._build_source_text(retrieved_docs)
        
        # Verify each claim
        supported_claims = []
        unsupported_claims = []
        
        for claim in claims:
            is_supported = self._check_claim_support(claim, source_text)
            if is_supported:
                supported_claims.append(claim)
            else:
                unsupported_claims.append(claim)
        
        # Calculate confidence
        total_claims = len(claims)
        if total_claims == 0:
            confidence = 1.0  # No claims to verify
        else:
            confidence = len(supported_claims) / total_claims
        
        # Detect hallucination
        is_hallucinating = confidence < 0.5  # More than half claims unsupported
        
        # Identify issues
        issues = []
        if is_hallucinating:
            issues.append("HALLUCINATION: More than 50% of claims are unsupported")
        if confidence < 0.7:
            issues.append(f"LOW CONFIDENCE: Only {confidence*100:.1f}% of claims verified")
        if len(unsupported_claims) > 0:
            issues.append(f"UNVERIFIED: {len(unsupported_claims)} claims cannot be verified")
        
        # Check for code-specific issues
        code_issues = self._check_code_quality(generated_answer)
        issues.extend(code_issues)
        
        logger.info(f"  - Confidence: {confidence*100:.1f}%")
        logger.info(f"  - Supported claims: {len(supported_claims)}/{total_claims}")
        
        return {
            'supported_claims': supported_claims,
            'unsupported_claims': unsupported_claims,
            'confidence': confidence,
            'is_hallucinating': is_hallucinating,
            'issues': issues,
            'total_claims': total_claims
        }
    
    def _extract_claims(self, text: str) -> List[str]:
        """
        Extract verifiable claims from text
        
        For code-focused answers, we extract:
        - Algorithm descriptions
        - Complexity statements
        - Implementation approaches
        """
        claims = []
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:  # Skip very short fragments
                continue
            
            # Skip code lines (they're implementation, not claims)
            if sentence.strip().startswith(('def ', 'class ', 'return ', 'if ', 'for ')):
                continue
            
            # Extract sentences that make claims about algorithms/approaches
            claim_indicators = [
                'use', 'approach', 'solution', 'algorithm', 'works',
                'requires', 'time complexity', 'space complexity',
                'initialize', 'iterate', 'calculate', 'check'
            ]
            
            if any(indicator in sentence.lower() for indicator in claim_indicators):
                claims.append(sentence)
            # Also include descriptive sentences
            elif len(sentence.split()) > 5:  # Substantial sentence
                claims.append(sentence)
        
        return claims[:10]  # Limit to top 10 claims
    
    def _build_source_text(self, documents: List[Dict[str, Any]]) -> str:
        """Build combined source text from documents"""
        texts = [doc.get('text', '') for doc in documents]
        return ' '.join(texts).lower()
    
    def _check_claim_support(self, claim: str, source_text: str) -> bool:
        """
        Check if a claim is supported by source text
        
        Uses fuzzy matching and keyword overlap
        """
        claim_lower = claim.lower()
        
        # Extract key terms from claim
        # Remove common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                      'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'this', 'that'}
        
        claim_words = set(claim_lower.split()) - stop_words
        
        # Check for significant overlap with source
        # If >50% of claim keywords appear in source, consider it supported
        matching_words = sum(1 for word in claim_words if word in source_text)
        
        if len(claim_words) == 0:
            return True  # Empty claim, no verification needed
        
        overlap_ratio = matching_words / len(claim_words)
        
        # For code-related claims, be more lenient (many terms are standard)
        threshold = 0.3 if any(term in claim_lower for term in ['algorithm', 'code', 'function']) else 0.5
        
        return overlap_ratio >= threshold
    
    def _check_code_quality(self, answer: str) -> List[str]:
        """
        Check for code-specific issues
        
        Returns list of detected issues
        """
        issues = []
        
        # Check if code is present when expected
        if '```python' in answer or 'def ' in answer:
            # Code is present - check for common issues
            
            # Check for incomplete code
            if answer.count('def ') > answer.count('return '):
                issues.append("CODE INCOMPLETE: Function may be missing return statement")
            
            # Check for syntax hints of incompleteness
            if answer.rstrip().endswith(('...', 'Here\'s a', 'Here is')):
                issues.append("CODE TRUNCATED: Answer appears to be cut off")
        
        # Check answer length
        if len(answer) < 50:
            issues.append("ANSWER TOO SHORT: Generated answer is very brief")
        
        return issues
    
    def suggest_regeneration(self, verification_result: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Determine if answer should be regenerated
        
        Returns:
            (should_regenerate, reason)
        """
        confidence = verification_result['confidence']
        issues = verification_result['issues']
        
        # Regenerate if confidence is very low
        if confidence < 0.3:
            return True, f"Confidence too low ({confidence*100:.1f}%)"
        
        # Regenerate if hallucinating
        if verification_result['is_hallucinating']:
            return True, "Answer contains hallucinations"
        
        # Regenerate if code is incomplete
        if any('TRUNCATED' in issue or 'INCOMPLETE' in issue for issue in issues):
            return True, "Code appears incomplete"
        
        return False, "Quality acceptable"
    
    def create_verification_report(self, verification_result: Dict[str, Any]) -> str:
        """
        Create human-readable verification report
        
        Returns formatted report string
        """
        report = []
        report.append("="*80)
        report.append("VERIFICATION REPORT")
        report.append("="*80)
        
        # Overall metrics
        confidence = verification_result['confidence']
        total = verification_result['total_claims']
        supported = len(verification_result['supported_claims'])
        
        report.append(f"\nOverall Confidence: {confidence*100:.1f}%")
        report.append(f"Claims Verified: {supported}/{total}")
        
        # Status
        if verification_result['is_hallucinating']:
            report.append("\n⚠️  WARNING: Answer may contain hallucinations")
        else:
            report.append("\n✓ Answer appears factually grounded")
        
        # Issues
        if verification_result['issues']:
            report.append("\nDetected Issues:")
            for issue in verification_result['issues']:
                report.append(f"  - {issue}")
        else:
            report.append("\n✓ No issues detected")
        
        # Unsupported claims
        if verification_result['unsupported_claims']:
            report.append("\nUnsupported Claims:")
            for claim in verification_result['unsupported_claims'][:3]:  # Show top 3
                report.append(f"  - {claim}")
        
        # Recommendation
        should_regen, reason = self.suggest_regeneration(verification_result)
        if should_regen:
            report.append(f"\n❌ RECOMMENDATION: Regenerate answer")
            report.append(f"   Reason: {reason}")
        else:
            report.append(f"\n✓ RECOMMENDATION: Accept answer")
        
        report.append("="*80)
        
        return "\n".join(report)


# Test function
def test_verifier():
    """Test the VerifierAgent"""
    logger.info("Testing VerifierAgent...")
    
    # Sample generated answer
    generated_answer = """
    To solve this problem, use a two-pointer approach. Initialize pointers at both ends
    of the array and move them inward. Track the maximum height from each side and calculate
    the trapped water. The time complexity is O(n) and space complexity is O(1).
    
    ```python
    def trap(height):
        left, right = 0, len(height) - 1
        left_max = right_max = 0
        water = 0
        
        while left < right:
            if height[left] < height[right]:
                left_max = max(left_max, height[left])
                water += left_max - height[left]
                left += 1
            else:
                right_max = max(right_max, height[right])
                water += right_max - height[right]
                right -= 1
        
        return water
    ```
    """
    
    # Sample sources
    sources = [
        {'text': 'Use two pointers starting from both ends of the array.', 'doc_id': 'doc1'},
        {'text': 'Track maximum height and calculate water at each position.', 'doc_id': 'doc2'},
        {'text': 'The algorithm runs in O(n) time with O(1) space.', 'doc_id': 'doc3'}
    ]
    
    # Verify
    verifier = VerifierAgent()
    result = verifier.verify(
        query="How to trap rain water?",
        generated_answer=generated_answer,
        retrieved_docs=sources
    )
    
    # Print report
    report = verifier.create_verification_report(result)
    print(report)


if __name__ == "__main__":
    test_verifier()