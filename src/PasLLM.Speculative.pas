(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Speculative;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Types;

type EPasLLMSpeculative=class(Exception);

     // Sources of draft tokens for speculative decoding
     TPasLLMSpeculativeMode=
      (
       Off,          // Normal decoding, one forward pass per token
       Auto,         // Multi-token prediction heads when the model has them, otherwise a draft model when one is set,
                     // otherwise prompt lookup, each round only where the measured costs let it pay
       PromptLookup, // Continuations of n-gram matches in the context
       DraftModel,   // A smaller model with the same tokenizer and vocabulary
       MTP           // The multi-token prediction heads of the model
      );

     { TPasLLMSamplerDistribution }

     // Distribution of the next token after the complete sampler chain. A point mass is one token with probability
     // one, as in greedy decoding or a prompt lookup draft. Otherwise distinct candidates carry weights in the order in
     // which a draw walks them, and the probability of a candidate is its weight divided by the total.
     TPasLLMSamplerDistribution=class
      private
       fVocabularySize:TPasLLMInt32;
       fPointMass:Boolean;
       fToken:TPasLLMInt32;
       fCount:TPasLLMInt32;
       fTokens:TPasLLMInt32DynamicArray;
       fWeights:TPasLLMFloatDynamicArray;
       fTotal:TPasLLMFloat;
       fDense:TPasLLMFloatDynamicArray; // Weight per vocabulary entry, zero outside the candidates
       function GetCandidateToken(const aIndex:TPasLLMInt32):TPasLLMInt32;
       function GetCandidateWeight(const aIndex:TPasLLMInt32):TPasLLMFloat;
      public
       constructor Create(const aVocabularySize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       // Removes every candidate
       procedure Clear;
       // One token with probability one
       procedure SetPointMass(const aToken:TPasLLMInt32);
       // Appends a candidate and adds its weight to the total
       procedure Add(const aToken:TPasLLMInt32;const aWeight:TPasLLMFloat);
       // As Clear followed by Add of the tokens 0 to aCount-1 in this order with the weights aWeights^[token], none of
       // them -0, with the total set to aTotal at the end
       procedure AddAll(const aWeights:PPasLLMFloatArray;const aCount:TPasLLMInt32;const aTotal:TPasLLMFloat);
       procedure Assign(const aSource:TPasLLMSamplerDistribution);
       function Probability(const aToken:TPasLLMInt32):TPasLLMDouble;
       // The candidate with the largest weight, the first of equal ones
       function MostLikely:TPasLLMInt32;
       // The candidate where the cumulative weights pass aCoin*Total, aCoin in [0,1)
       function Draw(const aCoin:TPasLLMDouble):TPasLLMInt32;
       // A token from the normalized residual max(0,p-q) of this distribution p and the draft distribution q
       function DrawResidual(const aDraft:TPasLLMSamplerDistribution;const aCoin:TPasLLMDouble):TPasLLMInt32;
      public
       property VocabularySize:TPasLLMInt32 read fVocabularySize;
       property PointMass:Boolean read fPointMass;
       property Token:TPasLLMInt32 read fToken;
       property Count:TPasLLMInt32 read fCount;
       // Sum of the weights; a sampler may set the total of its own normalization instead
       property Total:TPasLLMFloat read fTotal write fTotal;
       property CandidateTokens[const aIndex:TPasLLMInt32]:TPasLLMInt32 read GetCandidateToken;
       property CandidateWeights[const aIndex:TPasLLMInt32]:TPasLLMFloat read GetCandidateWeight;
     end;

     TPasLLMSamplerDistributions=array of TPasLLMSamplerDistribution;

     { TPasLLMSpeculativeDraft }

     // Draft tokens of one round, each with the distribution it was drawn from
     TPasLLMSpeculativeDraft=class
      private
       fVocabularySize:TPasLLMInt32;
       fCount:TPasLLMInt32;
       fTokens:TPasLLMInt32DynamicArray;
       fDistributions:TPasLLMSamplerDistributions;
       function GetToken(const aIndex:TPasLLMInt32):TPasLLMInt32;
       function GetDistribution(const aIndex:TPasLLMInt32):TPasLLMSamplerDistribution;
      public
       constructor Create(const aVocabularySize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Clear;
       // Appends a draft token whose distribution is a point mass at it
       procedure AddPointMass(const aToken:TPasLLMInt32);
       // Appends a draft position and returns its empty distribution; SetToken stores the token drawn from it
       function AddDistribution:TPasLLMSamplerDistribution;
       procedure SetToken(const aIndex,aToken:TPasLLMInt32);
      public
       property VocabularySize:TPasLLMInt32 read fVocabularySize;
       property Count:TPasLLMInt32 read fCount;
       property Tokens[const aIndex:TPasLLMInt32]:TPasLLMInt32 read GetToken;
       property Distributions[const aIndex:TPasLLMInt32]:TPasLLMSamplerDistribution read GetDistribution;
     end;

     // Running estimate of the seconds one operation takes
     TPasLLMSpeculativeCost=record
      Seconds:TPasLLMDouble;
      Samples:TPasLLMInt32;
      Step:TPasLLMDouble; // Of a block size, the cost of a single step when it was last measured, zero before any step
     end;
     PPasLLMSpeculativeCost=^TPasLLMSpeculativeCost;

     TPasLLMSpeculativeCosts=array of TPasLLMSpeculativeCost;

     { TPasLLMSpeculativeTarget }

     // A decoder that checks a block of tokens at once. Verify computes the tokens from the current position on and
     // returns the logits of every row, row i predicting the token after the i-th token of the block. Commit keeps the
     // first rows and drops the others without recomputing anything. The target also keeps the measured seconds of its
     // blocks per size and of its single steps, from which a decoder estimates what a round costs. A block size
     // measured while a single step took over a ninth longer than now, as before the machine reached its pace, counts
     // as unmeasured again.
     TPasLLMSpeculativeTarget=class
      private
       fBlockCosts:TPasLLMSpeculativeCosts; // Indexed by the rows of the block
       fStepCost:TPasLLMSpeculativeCost;
       function EstimateBlockCost(const aRows:TPasLLMInt32):TPasLLMDouble;
      public
       constructor Create;
       destructor Destroy; override;
       // Entries per row of the logits from Verify
       function VocabularySize:TPasLLMInt32; virtual; abstract;
       // Tokens the decoder holds, Verify continues there
       function Position:TPasLLMInt32; virtual; abstract;
       // Most tokens one Verify takes at the current position, at least one
       function MaximumBlock:TPasLLMInt32; virtual; abstract;
       // Logits of every row of aTokens computed from Position on, valid until the next call. The rows stay pending
       // until Commit. RowLogits finds the row of each token in the result.
       function Verify(const aTokens:array of TPasLLMInt32):PPasLLMFloatArray; virtual; abstract;
       // Row aRow in the result aRows of the last Verify, by default one row after another
       function RowLogits(const aRows:PPasLLMFloatArray;const aRow:TPasLLMInt32):PPasLLMFloatArray; virtual;
       // Keeps the first aCount rows of the last Verify, the decoder then holds Position+aCount tokens
       procedure Commit(const aCount:TPasLLMInt32); virtual; abstract;
       // Computes and keeps aTokens without logits
       procedure Prefill(const aTokens:array of TPasLLMInt32); virtual;
       // Drops the tokens from aPosition on, false when the decoder cannot go back that far
       function Rewind(const aPosition:TPasLLMInt32):Boolean; virtual;
       // Goes back to a position at most aPosition from which the decoder continues without recomputing anything and
       // returns it, -1 when it cannot go back at all. The tokens between the result and aPosition are the caller's
       // to compute again.
       function Resume(const aPosition:TPasLLMInt32):TPasLLMInt32; virtual;
       // Computes and keeps one token and returns the logits after it, valid until the next call; a single step
       // without a pending block
       function Advance(const aToken:TPasLLMInt32):PPasLLMFloatArray; virtual;
       // Keeps the state at the current position, so that a later Resume to it or beyond is cheap
       procedure Checkpoint; virtual;
       // Measured seconds of one Verify and Commit of aRows rows, and of one Advance
       procedure RecordBlockCost(const aRows:TPasLLMInt32;const aSeconds:TPasLLMDouble);
       procedure RecordStepCost(const aSeconds:TPasLLMDouble);
       procedure ResetCosts;
       // Estimated seconds of a block of aRows rows from the measured sizes around it; without measurements in units
       // of one step
       function BlockCost(const aRows:TPasLLMInt32):TPasLLMDouble;
       // Estimated seconds of one Advance
       function StepCost:TPasLLMDouble;
       function BlockCostSamples(const aRows:TPasLLMInt32):TPasLLMInt32;
       function StepCostSamples:TPasLLMInt32;
     end;

     TPasLLMSpeculativeDecoder=class;

     // Applies the sampler chain to the logits of one row, which it may change, and stores the distribution of the
     // next token
     TPasLLMSpeculativeOnDistribution=procedure(const aSender:TObject;const aLogits:PPasLLMFloatArray;const aDistribution:TPasLLMSamplerDistribution) of object;

     // A uniform random number in [0,1)
     TPasLLMSpeculativeOnRandom=function(const aSender:TObject):TPasLLMDouble of object;

     // Asked before every further token of a round, false ends the round there
     TPasLLMSpeculativeOnContinue=function(const aSender:TPasLLMSpeculativeDecoder):Boolean of object;

     // Receives every emitted token in order, false ends the round after it
     TPasLLMSpeculativeOnToken=function(const aSender:TPasLLMSpeculativeDecoder;const aToken:TPasLLMInt32):Boolean of object;

     { TPasLLMDrafter }

     // A source of draft tokens. It follows the context through Reset and Accept, and Draft proposes how the context
     // continues.
     TPasLLMDrafter=class
      private
       fContext:TPasLLMInt32DynamicArray;
       fCount:TPasLLMInt32;
       fDraftCost:TPasLLMSpeculativeCost; // Seconds per draft token
       fProbeCost:TPasLLMSpeculativeCost; // Seconds of Prepare in a probe after a pause
      public
       constructor Create;
       destructor Destroy; override;
       // Forgets the context
       procedure Reset; virtual;
       // Appends tokens to the context
       procedure Accept(const aTokens:array of TPasLLMInt32); virtual;
       // Up to aMaximum tokens that may follow the context, each with its distribution, valid until the next call
       function Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft; virtual; abstract;
       // Called for every round without drafts at a depth of zero; a drafter may stop following the target until its
       // next Draft
       procedure Pause; virtual;
       // Called before each Draft and not counted in its cost; a drafter that stopped following starts up again here
       procedure Prepare; virtual;
       // Measured seconds of one Draft that gave aTokens tokens
       procedure RecordCost(const aTokens:TPasLLMInt32;const aSeconds:TPasLLMDouble);
       // Estimated seconds per draft token, zero before the second measurement
       function DraftCost:TPasLLMDouble;
       // Tokens that Prepare computes at most to start up after a pause, zero by default
       function StartTokens:TPasLLMInt32; virtual;
       // Measured seconds of Prepare in a round that drafts again after a pause
       procedure RecordProbeCost(const aSeconds:TPasLLMDouble);
       // Estimated seconds of Prepare after a pause; before the first measurement StartTokens draft tokens
       function ProbeCost:TPasLLMDouble;
      public
       property Context:TPasLLMInt32DynamicArray read fContext;
       property Count:TPasLLMInt32 read fCount;
     end;

     { TPasLLMPromptLookupDrafter }

     // Drafts the tokens that followed the latest earlier occurrence of the last n tokens of the context, with n from
     // NGramMaximum down to NGramMinimum
     TPasLLMPromptLookupDrafter=class(TPasLLMDrafter)
      private
       fNGramMaximum:TPasLLMInt32;
       fNGramMinimum:TPasLLMInt32;
       fMaximumTokens:TPasLLMInt32;
       fDraft:TPasLLMSpeculativeDraft;
      public
       constructor Create(const aVocabularySize:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       function Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft; override;
      public
       property NGramMaximum:TPasLLMInt32 read fNGramMaximum write fNGramMaximum;
       property NGramMinimum:TPasLLMInt32 read fNGramMinimum write fNGramMinimum;
       // Most tokens of one draft, zero leaves the limit to the caller
       property MaximumTokens:TPasLLMInt32 read fMaximumTokens write fMaximumTokens;
     end;

     { TPasLLMDraftModelDrafter }

     // Drafts with a second decoder of the same vocabulary. The decoder holds a part of the context from Offset on; the
     // drafter takes back what the context no longer shares, computes what the decoder lacks and then the drafts one
     // after another, each drawn from the distribution of the decoder. After a pause, the tokens to compute grow with
     // its length, so a gap longer than Window starts the decoder again from the last Window tokens of the context.
     TPasLLMDraftModelDrafter=class(TPasLLMDrafter)
      private
       fTarget:TPasLLMSpeculativeTarget;
       fHeld:TPasLLMInt32DynamicArray; // Tokens the draft decoder holds, from context position fOffset on
       fCountHeld:TPasLLMInt32;
       fOffset:TPasLLMInt32;
       fWindow:TPasLLMInt32;
       fPaused:Boolean;
       fDraft:TPasLLMSpeculativeDraft;
       fOnDistribution:TPasLLMSpeculativeOnDistribution;
       fOnRandom:TPasLLMSpeculativeOnRandom;
       procedure Hold(const aToken:TPasLLMInt32);
       function CatchUp:Boolean;
      public
       constructor Create(const aTarget:TPasLLMSpeculativeTarget); reintroduce;
       destructor Destroy; override;
       procedure Pause; override;
       procedure Prepare; override;
       function StartTokens:TPasLLMInt32; override;
       function Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft; override;
      public
       property Target:TPasLLMSpeculativeTarget read fTarget;
       property CountHeld:TPasLLMInt32 read fCountHeld;
       // Context position of the first token the decoder holds
       property Offset:TPasLLMInt32 read fOffset;
       // Most tokens computed to catch up after a pause (64), zero for the whole gap
       property Window:TPasLLMInt32 read fWindow write fWindow;
       property OnDistribution:TPasLLMSpeculativeOnDistribution read fOnDistribution write fOnDistribution;
       property OnRandom:TPasLLMSpeculativeOnRandom read fOnRandom write fOnRandom;
     end;

     // Counters of a speculative decoder since its creation or the last ResetStatistics
     TPasLLMSpeculativeStatistics=record
      Rounds:TPasLLMInt64;   // Verification rounds
      Drafted:TPasLLMInt64;  // Draft tokens verified
      Tested:TPasLLMInt64;   // Draft tokens that reached the acceptance test
      Accepted:TPasLLMInt64; // Draft tokens accepted
      Emitted:TPasLLMInt64;  // Tokens emitted: accepted drafts, replacements and bonus tokens
      Stopped:TPasLLMInt64;  // Rounds the caller ended after an accepted draft, before their last row
      Plain:TPasLLMInt64;    // Rounds of a single step without drafts, as the depth was zero or the drafter had none
      Probes:TPasLLMInt64;   // Rounds that drafted at a depth of zero to measure the acceptance again
     end;

     // Seconds of a monotonic clock
     TPasLLMSpeculativeOnTime=function:TPasLLMDouble of object;

     { TPasLLMSpeculativeDecoder }

     // Speculative decoding of a target with a drafter: draft, verify in one block, accept, commit. A greedy target
     // keeps a draft where it is the token of the target. Otherwise a draft is accepted with probability min(1,p/q)
     // and a rejected one replaced by a draw from the normalized residual max(0,p-q) (Leviathan, Kalman and Matias
     // 2023; Chen et al. 2023), so every emitted token is distributed exactly as the sampler chain gives it. After the
     // last accepted draft the row behind it yields one more token.
     // The adaptive depth is the one with the most expected tokens per second: k drafts yield 1+a+...+a^k tokens at
     // the running acceptance rate a and cost a block of k+1 rows plus k draft tokens, measured online per target and
     // drafter, plus the sampler chain and the caller for each of these tokens. Drafts that hold or fail together, as
     // those of prompt lookup, make deep drafts look better than they are, so the depth is chosen among those up to a
     // ramp that grows by one doubling per round whose drafts all held and falls to one past the last held draft. A
     // depth of zero, allowed down to MinimumDraft, is a single step; drafting starts again from it only at 5% expected
     // gain, a depth stays down to 2%. At a depth of zero a cheap drafter still drafts one token to follow the
     // acceptance, an expensive one pauses and is probed again once the single steps outweigh what a probe costs, the
     // start of the drafter after the pause included; where the measured costs leave no depth that could gain even if
     // every draft held, neither happens but for a rare probe.
     TPasLLMSpeculativeDecoder=class
      private
       fTarget:TPasLLMSpeculativeTarget;
       fDrafter:TPasLLMDrafter;
       fClient:TObject;
       fMaximumDraft:TPasLLMInt32;
       fMinimumDraft:TPasLLMInt32;
       fAdaptive:Boolean;
       fDepth:TPasLLMInt32;
       fExpectedGain:TPasLLMDouble;
       fAcceptedWeight:TPasLLMDouble;
       fTestedWeight:TPasLLMDouble;
       fRamp:TPasLLMInt32; // Most depth of the next round, doubled by each round whose drafts all held
       fCountPlain:TPasLLMInt32; // Single steps at a depth of zero since the last probe
       fRoundsSinceStep:TPasLLMInt32; // Verification rounds since the last single step
       fTokenCost:TPasLLMSpeculativeCost; // Seconds of the sampler chain and the caller per row
       fBlock:TPasLLMInt32DynamicArray;
       fEmitted:TPasLLMInt32DynamicArray;
       fCountEmitted:TPasLLMInt32;
       fDistribution:TPasLLMSamplerDistribution;
       fShadow:TPasLLMSamplerDistribution;
       fStatistics:TPasLLMSpeculativeStatistics;
       fOnDistribution:TPasLLMSpeculativeOnDistribution;
       fOnRandom:TPasLLMSpeculativeOnRandom;
       fOnContinue:TPasLLMSpeculativeOnContinue;
       fOnToken:TPasLLMSpeculativeOnToken;
       fOnTime:TPasLLMSpeculativeOnTime;
       procedure SetTarget(const aValue:TPasLLMSpeculativeTarget);
       procedure SetDrafter(const aValue:TPasLLMDrafter);
       procedure SetMaximumDraft(const aValue:TPasLLMInt32);
       procedure SetMinimumDraft(const aValue:TPasLLMInt32);
       procedure SetAdaptive(const aValue:Boolean);
       function GetAcceptanceRate:TPasLLMDouble;
       function GetEmitted(const aIndex:TPasLLMInt32):TPasLLMInt32;
       function NextRandom:TPasLLMDouble;
       function Now:TPasLLMDouble;
       function DrawToken(const aDistribution:TPasLLMSamplerDistribution):TPasLLMInt32;
       function Cheap:Boolean;
       function CanGain:Boolean;
       function SingleStep(const aLastToken:TPasLLMInt32;const aIdle:Boolean):TPasLLMInt32;
       procedure Adapt(const aTested,aAccepted:TPasLLMDouble);
      public
       constructor Create(const aTarget:TPasLLMSpeculativeTarget;const aDrafter:TPasLLMDrafter); reintroduce;
       destructor Destroy; override;
       // Hands the context to the drafter
       procedure Start(const aContext:array of TPasLLMInt32);
       // One round after the pending token aLastToken. Returns the number of emitted tokens, the last of which is
       // pending as aLastToken was.
       function Step(const aLastToken:TPasLLMInt32):TPasLLMInt32;
       // Acceptance test of a draft token drawn from aDraft against the target distribution aTarget; aToken is the
       // draft when it is accepted, otherwise its replacement
       function AcceptDraft(const aTarget,aDraft:TPasLLMSamplerDistribution;const aDraftToken:TPasLLMInt32;out aToken:TPasLLMInt32):Boolean;
       procedure ResetStatistics;
      public
       property Target:TPasLLMSpeculativeTarget read fTarget write SetTarget;
       property Drafter:TPasLLMDrafter read fDrafter write SetDrafter;
       // The object whose context the drafter follows, for callers that share one decoder
       property Client:TObject read fClient write fClient;
       property MaximumDraft:TPasLLMInt32 read fMaximumDraft write SetMaximumDraft;
       // Smallest depth of the adaptive choice, zero lets it decode without drafts where they would not pay (1)
       property MinimumDraft:TPasLLMInt32 read fMinimumDraft write SetMinimumDraft;
       property Adaptive:Boolean read fAdaptive write SetAdaptive;
       // Draft tokens of the next round
       property Depth:TPasLLMInt32 read fDepth;
       // Expected tokens per second at that depth relative to single steps
       property ExpectedGain:TPasLLMDouble read fExpectedGain;
       // Running estimate of the probability that a draft token is accepted
       property AcceptanceRate:TPasLLMDouble read GetAcceptanceRate;
       property Statistics:TPasLLMSpeculativeStatistics read fStatistics;
       // Tokens of the last round
       property CountEmitted:TPasLLMInt32 read fCountEmitted;
       property Emitted[const aIndex:TPasLLMInt32]:TPasLLMInt32 read GetEmitted;
       property OnDistribution:TPasLLMSpeculativeOnDistribution read fOnDistribution write fOnDistribution;
       property OnRandom:TPasLLMSpeculativeOnRandom read fOnRandom write fOnRandom;
       property OnContinue:TPasLLMSpeculativeOnContinue read fOnContinue write fOnContinue;
       property OnToken:TPasLLMSpeculativeOnToken read fOnToken write fOnToken;
       // The clock of the cost measurements; without one the depth follows the acceptance rate and costs in units of
       // one step
       property OnTime:TPasLLMSpeculativeOnTime read fOnTime write fOnTime;
     end;

function PasLLMSpeculativeModeToString(const aMode:TPasLLMSpeculativeMode):TPasLLMUTF8String;
function PasLLMSpeculativeModeFromString(const aValue:TPasLLMUTF8String;out aMode:TPasLLMSpeculativeMode):Boolean;

implementation

// At a depth of zero an expensive drafter drafts three tokens again once the single steps since the last probe took
// 64 times what the probe costs more than a single step, which bounds the probes to under two percent of the time.
// Where a depth of zero is allowed, a single step is measured at least twice and again after 256 verification rounds.
// Drafting starts from a depth of zero at 5% expected gain and stays down to 2%. Where the measured costs leave no
// depth that gain even if every draft held, no probe and no shadow draft runs, but for a probe every 4096 single steps.
const SpeculativeProbeDepth=3;
      SpeculativeProbeRatio=64;
      SpeculativeStepInterval=256;
      SpeculativeRecheckInterval=4096;
      SpeculativeStartMargin:TPasLLMDouble=1.05;
      SpeculativeKeepMargin:TPasLLMDouble=1.02;

function PasLLMSpeculativeModeToString(const aMode:TPasLLMSpeculativeMode):TPasLLMUTF8String;
begin
 case aMode of
  TPasLLMSpeculativeMode.Auto:begin
   result:='auto';
  end;
  TPasLLMSpeculativeMode.PromptLookup:begin
   result:='lookup';
  end;
  TPasLLMSpeculativeMode.DraftModel:begin
   result:='draft';
  end;
  TPasLLMSpeculativeMode.MTP:begin
   result:='mtp';
  end;
  else begin
   result:='off';
  end;
 end;
end;

function PasLLMSpeculativeModeFromString(const aValue:TPasLLMUTF8String;out aMode:TPasLLMSpeculativeMode):Boolean;
var Value:TPasLLMUTF8String;
begin
 Value:=TPasLLMUTF8String(LowerCase(Trim(String(aValue))));
 result:=true;
 if (Value='off') or (Value='none') or (Value='0') then begin
  aMode:=TPasLLMSpeculativeMode.Off;
 end else if Value='auto' then begin
  aMode:=TPasLLMSpeculativeMode.Auto;
 end else if (Value='lookup') or (Value='prompt-lookup') then begin
  aMode:=TPasLLMSpeculativeMode.PromptLookup;
 end else if (Value='draft') or (Value='draft-model') then begin
  aMode:=TPasLLMSpeculativeMode.DraftModel;
 end else if Value='mtp' then begin
  aMode:=TPasLLMSpeculativeMode.MTP;
 end else begin
  aMode:=TPasLLMSpeculativeMode.Off;
  result:=false;
 end;
end;

// Folds a measurement into a running cost. The first call of an operation may include one-time setup, so the second
// keeps the smaller of the two; later ones blend in, with outliers clipped to four times the estimate.
procedure UpdateCost(var aCost:TPasLLMSpeculativeCost;const aSeconds:TPasLLMDouble);
const Blend:TPasLLMDouble=0.2;
      Clip:TPasLLMDouble=4.0;
var Seconds:TPasLLMDouble;
begin
 if not (aSeconds>=0.0) then begin
  exit;
 end;
 inc(aCost.Samples);
 if aCost.Samples=1 then begin
  aCost.Seconds:=aSeconds;
 end else if aCost.Samples=2 then begin
  if aSeconds<aCost.Seconds then begin
   aCost.Seconds:=aSeconds;
  end;
 end else begin
  Seconds:=aSeconds;
  if Seconds>(aCost.Seconds*Clip) then begin
   Seconds:=aCost.Seconds*Clip;
  end;
  aCost.Seconds:=aCost.Seconds+((Seconds-aCost.Seconds)*Blend);
 end;
end;

{ TPasLLMSamplerDistribution }

constructor TPasLLMSamplerDistribution.Create(const aVocabularySize:TPasLLMInt32);
begin
 inherited Create;
 fVocabularySize:=aVocabularySize;
 fPointMass:=false;
 fToken:=-1;
 fCount:=0;
 fTokens:=nil;
 fWeights:=nil;
 fTotal:=0.0;
 fDense:=nil;
end;

destructor TPasLLMSamplerDistribution.Destroy;
begin
 fTokens:=nil;
 fWeights:=nil;
 fDense:=nil;
 inherited Destroy;
end;

function TPasLLMSamplerDistribution.GetCandidateToken(const aIndex:TPasLLMInt32):TPasLLMInt32;
begin
 result:=fTokens[aIndex];
end;

function TPasLLMSamplerDistribution.GetCandidateWeight(const aIndex:TPasLLMInt32):TPasLLMFloat;
begin
 result:=fWeights[aIndex];
end;

procedure TPasLLMSamplerDistribution.Clear;
var Index:TPasLLMInt32;
begin

 // Only the entries of the candidates are nonzero
 if length(fDense)>0 then begin
  for Index:=0 to fCount-1 do begin
   fDense[fTokens[Index]]:=0.0;
  end;
 end;

 fPointMass:=false;
 fToken:=-1;
 fCount:=0;
 fTotal:=0.0;

end;

procedure TPasLLMSamplerDistribution.SetPointMass(const aToken:TPasLLMInt32);
begin
 Clear;
 fPointMass:=true;
 fToken:=aToken;
 fTotal:=1.0;
end;

procedure TPasLLMSamplerDistribution.Add(const aToken:TPasLLMInt32;const aWeight:TPasLLMFloat);
var Index:TPasLLMInt32;
begin

 if (aToken<0) or (aToken>=fVocabularySize) then begin
  raise EPasLLMSpeculative.Create('Candidate token outside the vocabulary');
 end;
 if fPointMass then begin
  Clear;
 end;

 // The dense weights are allocated with the first candidate
 if length(fDense)<>fVocabularySize then begin
  SetLength(fDense,fVocabularySize);
  FillChar(fDense[0],fVocabularySize*SizeOf(TPasLLMFloat),#0);
 end;
 if length(fTokens)<=fCount then begin
  SetLength(fTokens,(fCount*2)+16);
  SetLength(fWeights,length(fTokens));
 end;

 Index:=fCount;
 inc(fCount);
 fTokens[Index]:=aToken;
 fWeights[Index]:=aWeight;
 fDense[aToken]:=fDense[aToken]+aWeight;
 fTotal:=fTotal+aWeight;

end;

// The dense entries are zero after Clear, and zero plus a weight other than -0 is that weight
procedure TPasLLMSamplerDistribution.AddAll(const aWeights:PPasLLMFloatArray;const aCount:TPasLLMInt32;const aTotal:TPasLLMFloat);
var Index:TPasLLMInt32;
begin

 if (aCount<0) or (aCount>fVocabularySize) then begin
  raise EPasLLMSpeculative.Create('Candidate token outside the vocabulary');
 end;
 Clear;

 if length(fDense)<>fVocabularySize then begin
  SetLength(fDense,fVocabularySize);
  FillChar(fDense[0],fVocabularySize*SizeOf(TPasLLMFloat),#0);
 end;
 if length(fTokens)<aCount then begin
  SetLength(fTokens,aCount);
  SetLength(fWeights,aCount);
 end;

 for Index:=0 to aCount-1 do begin
  fTokens[Index]:=Index;
 end;
 if aCount>0 then begin
  Move(aWeights^[0],fWeights[0],aCount*SizeOf(TPasLLMFloat));
  Move(aWeights^[0],fDense[0],aCount*SizeOf(TPasLLMFloat));
 end;
 fCount:=aCount;
 fTotal:=aTotal;

end;

procedure TPasLLMSamplerDistribution.Assign(const aSource:TPasLLMSamplerDistribution);
var Index:TPasLLMInt32;
begin
 if aSource.fVocabularySize<>fVocabularySize then begin
  raise EPasLLMSpeculative.Create('Distribution of another vocabulary');
 end;
 if aSource.fPointMass then begin
  SetPointMass(aSource.fToken);
 end else begin
  Clear;
  for Index:=0 to aSource.fCount-1 do begin
   Add(aSource.fTokens[Index],aSource.fWeights[Index]);
  end;
  fTotal:=aSource.fTotal;
 end;
end;

function TPasLLMSamplerDistribution.Probability(const aToken:TPasLLMInt32):TPasLLMDouble;
begin
 if fPointMass then begin
  if aToken=fToken then begin
   result:=1.0;
  end else begin
   result:=0.0;
  end;
 end else if (aToken>=0) and (aToken<length(fDense)) and (fTotal>0.0) then begin
  result:=TPasLLMDouble(fDense[aToken])/TPasLLMDouble(fTotal);
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMSamplerDistribution.MostLikely:TPasLLMInt32;
var Index:TPasLLMInt32;
    Weight:TPasLLMFloat;
begin
 if fPointMass then begin
  result:=fToken;
 end else if fCount>0 then begin
  result:=fTokens[0];
  Weight:=fWeights[0];
  for Index:=1 to fCount-1 do begin
   if Weight<fWeights[Index] then begin
    Weight:=fWeights[Index];
    result:=fTokens[Index];
   end;
  end;
 end else begin
  result:=-1;
 end;
end;

function TPasLLMSamplerDistribution.Draw(const aCoin:TPasLLMDouble):TPasLLMInt32;
var Index:TPasLLMInt32;
    Threshold,CDF:TPasLLMFloat;
begin
 if fPointMass then begin
  result:=fToken;
 end else if fCount>0 then begin

  // Cumulative weights in single precision, in the order of the candidates
  Threshold:=aCoin*fTotal;
  CDF:=0.0;
  for Index:=0 to fCount-1 do begin
   CDF:=CDF+fWeights[Index];
   if Threshold<CDF then begin
    result:=fTokens[Index];
    exit;
   end;
  end;

  // Rounding left the threshold beyond the sum
  result:=fTokens[fCount-1];

 end else begin
  result:=-1;
 end;
end;

function TPasLLMSamplerDistribution.DrawResidual(const aDraft:TPasLLMSamplerDistribution;const aCoin:TPasLLMDouble):TPasLLMInt32;
var Index,Last:TPasLLMInt32;
    Scale,Sum,Threshold,CDF,Value:TPasLLMDouble;
begin

 // A point mass is its own residual
 if fPointMass then begin
  result:=fToken;
  exit;
 end;
 if (fCount=0) or (not (fTotal>0.0)) then begin
  result:=-1;
  exit;
 end;

 // Mass of max(0,p-q) over the candidates of p, the residual is zero outside them
 Scale:=1.0/TPasLLMDouble(fTotal);
 Sum:=0.0;
 for Index:=0 to fCount-1 do begin
  Value:=(TPasLLMDouble(fWeights[Index])*Scale)-aDraft.Probability(fTokens[Index]);
  if Value>0.0 then begin
   Sum:=Sum+Value;
  end;
 end;

 // Where p nowhere exceeds q the draft is accepted with certainty up to rounding; then p itself is the answer
 if not (Sum>0.0) then begin
  result:=Draw(aCoin);
  exit;
 end;

 // Walk the residual in the order of the candidates
 Threshold:=aCoin*Sum;
 CDF:=0.0;
 Last:=-1;
 for Index:=0 to fCount-1 do begin
  Value:=(TPasLLMDouble(fWeights[Index])*Scale)-aDraft.Probability(fTokens[Index]);
  if Value>0.0 then begin
   CDF:=CDF+Value;
   Last:=fTokens[Index];
   if Threshold<CDF then begin
    result:=Last;
    exit;
   end;
  end;
 end;
 result:=Last;

end;

{ TPasLLMSpeculativeDraft }

constructor TPasLLMSpeculativeDraft.Create(const aVocabularySize:TPasLLMInt32);
begin
 inherited Create;
 fVocabularySize:=aVocabularySize;
 fCount:=0;
 fTokens:=nil;
 fDistributions:=nil;
end;

destructor TPasLLMSpeculativeDraft.Destroy;
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(fDistributions)-1 do begin
  FreeAndNil(fDistributions[Index]);
 end;
 fDistributions:=nil;
 fTokens:=nil;
 inherited Destroy;
end;

function TPasLLMSpeculativeDraft.GetToken(const aIndex:TPasLLMInt32):TPasLLMInt32;
begin
 result:=fTokens[aIndex];
end;

function TPasLLMSpeculativeDraft.GetDistribution(const aIndex:TPasLLMInt32):TPasLLMSamplerDistribution;
begin
 result:=fDistributions[aIndex];
end;

procedure TPasLLMSpeculativeDraft.Clear;
begin
 fCount:=0;
end;

function TPasLLMSpeculativeDraft.AddDistribution:TPasLLMSamplerDistribution;
var Index,OldLength:TPasLLMInt32;
begin

 // Positions grow in steps and keep their distributions for later rounds
 if length(fTokens)<=fCount then begin
  SetLength(fTokens,(fCount*2)+16);
 end;
 if length(fDistributions)<=fCount then begin
  OldLength:=length(fDistributions);
  SetLength(fDistributions,(fCount*2)+16);
  for Index:=OldLength to length(fDistributions)-1 do begin
   fDistributions[Index]:=nil;
  end;
 end;

 result:=fDistributions[fCount];
 if not assigned(result) then begin
  result:=TPasLLMSamplerDistribution.Create(fVocabularySize);
  fDistributions[fCount]:=result;
 end;
 result.Clear;
 fTokens[fCount]:=-1;
 inc(fCount);

end;

procedure TPasLLMSpeculativeDraft.AddPointMass(const aToken:TPasLLMInt32);
begin
 AddDistribution.SetPointMass(aToken);
 fTokens[fCount-1]:=aToken;
end;

procedure TPasLLMSpeculativeDraft.SetToken(const aIndex,aToken:TPasLLMInt32);
begin
 fTokens[aIndex]:=aToken;
end;

{ TPasLLMSpeculativeTarget }

constructor TPasLLMSpeculativeTarget.Create;
begin
 inherited Create;
 fBlockCosts:=nil;
 fStepCost:=Default(TPasLLMSpeculativeCost);
end;

destructor TPasLLMSpeculativeTarget.Destroy;
begin
 fBlockCosts:=nil;
 inherited Destroy;
end;

procedure TPasLLMSpeculativeTarget.Prefill(const aTokens:array of TPasLLMInt32);
var Index,Count:TPasLLMInt32;
begin
 Index:=0;
 while Index<length(aTokens) do begin
  Count:=min(length(aTokens)-Index,max(1,MaximumBlock));
  Verify(slice(PPasLLMInt32Array(@aTokens[Index])^,Count));
  Commit(Count);
  inc(Index,Count);
 end;
end;

function TPasLLMSpeculativeTarget.Rewind(const aPosition:TPasLLMInt32):Boolean;
begin
 result:=aPosition=Position;
end;

function TPasLLMSpeculativeTarget.RowLogits(const aRows:PPasLLMFloatArray;const aRow:TPasLLMInt32):PPasLLMFloatArray;
begin
 result:=@aRows^[TPasLLMSizeInt(aRow)*VocabularySize];
end;

function TPasLLMSpeculativeTarget.Resume(const aPosition:TPasLLMInt32):TPasLLMInt32;
begin
 if Rewind(aPosition) then begin
  result:=aPosition;
 end else if Rewind(0) then begin
  result:=0;
 end else begin
  result:=-1;
 end;
end;

function TPasLLMSpeculativeTarget.Advance(const aToken:TPasLLMInt32):PPasLLMFloatArray;
begin
 result:=Verify([aToken]);
 Commit(1);
end;

procedure TPasLLMSpeculativeTarget.Checkpoint;
begin
end;

procedure TPasLLMSpeculativeTarget.RecordBlockCost(const aRows:TPasLLMInt32;const aSeconds:TPasLLMDouble);
var Index,OldLength:TPasLLMInt32;
begin
 if aRows<1 then begin
  exit;
 end;
 if length(fBlockCosts)<=aRows then begin
  OldLength:=length(fBlockCosts);
  SetLength(fBlockCosts,aRows+1);
  for Index:=OldLength to length(fBlockCosts)-1 do begin
   fBlockCosts[Index]:=Default(TPasLLMSpeculativeCost);
  end;
 end;
 UpdateCost(fBlockCosts[aRows],aSeconds);
 if fStepCost.Samples>1 then begin
  fBlockCosts[aRows].Step:=fStepCost.Seconds;
 end;
end;

// The measurements of a block size taken while a single step took over a ninth longer than now no longer tell what
// the block costs: before the machine reached its pace they are too high, and with them drafting would not start
// again where it pays. Such a size is measured anew.
procedure TPasLLMSpeculativeTarget.RecordStepCost(const aSeconds:TPasLLMDouble);
const Stale:TPasLLMDouble=0.9;
var Index:TPasLLMInt32;
begin
 UpdateCost(fStepCost,aSeconds);
 if fStepCost.Samples>1 then begin
  for Index:=1 to length(fBlockCosts)-1 do begin
   if (fBlockCosts[Index].Samples>0) and (fStepCost.Seconds<(fBlockCosts[Index].Step*Stale)) then begin
    fBlockCosts[Index]:=Default(TPasLLMSpeculativeCost);
   end;
  end;
 end;
end;

procedure TPasLLMSpeculativeTarget.ResetCosts;
begin
 fBlockCosts:=nil;
 fStepCost:=Default(TPasLLMSpeculativeCost);
end;

// A size counts as measured from its second sample on, since the first call may include one-time setup; until then
// it is estimated from the measured sizes, chosen as they let expect and so measured again.
function TPasLLMSpeculativeTarget.BlockCost(const aRows:TPasLLMInt32):TPasLLMDouble;
begin
 if aRows<1 then begin
  result:=0.0;
 end else if (aRows<length(fBlockCosts)) and (fBlockCosts[aRows].Samples>1) then begin
  result:=fBlockCosts[aRows].Seconds;
 end else begin
  result:=EstimateBlockCost(aRows);
 end;
end;

// The cost of a block from the other measured sizes. Between two of them it is interpolated linearly. Past the largest
// it grows with the slope of the two largest, or by a quarter of a block of one per row while only one is known. Below
// the smallest it falls linearly towards the single step. Without any block a row costs a quarter of a step more, in
// units of one step while no step was measured either.
function TPasLLMSpeculativeTarget.EstimateBlockCost(const aRows:TPasLLMInt32):TPasLLMDouble;
const RowShare:TPasLLMDouble=0.25;
var Index,Lower,Upper,Previous:TPasLLMInt32;
    LowerCost,UpperCost,Slope:TPasLLMDouble;
begin

 // The measured sizes nearest below and above
 Lower:=0;
 for Index:=min(aRows,length(fBlockCosts))-1 downto 1 do begin
  if fBlockCosts[Index].Samples>1 then begin
   Lower:=Index;
   break;
  end;
 end;
 Upper:=0;
 for Index:=aRows+1 to length(fBlockCosts)-1 do begin
  if fBlockCosts[Index].Samples>1 then begin
   Upper:=Index;
   break;
  end;
 end;

 if (Lower>0) and (Upper>0) then begin

  // Between two measured sizes
  LowerCost:=fBlockCosts[Lower].Seconds;
  UpperCost:=fBlockCosts[Upper].Seconds;
  result:=LowerCost+(((UpperCost-LowerCost)*(aRows-Lower))/(Upper-Lower));

 end else if Lower>0 then begin

  // Past the largest measured size
  LowerCost:=fBlockCosts[Lower].Seconds;
  Previous:=0;
  for Index:=Lower-1 downto 1 do begin
   if fBlockCosts[Index].Samples>1 then begin
    Previous:=Index;
    break;
   end;
  end;
  if Previous>0 then begin
   Slope:=(LowerCost-fBlockCosts[Previous].Seconds)/(Lower-Previous);
   if Slope<0.0 then begin
    Slope:=0.0;
   end;
  end else begin
   Slope:=(RowShare*LowerCost)/(1.0+(RowShare*(Lower-1)));
  end;
  result:=LowerCost+(Slope*(aRows-Lower));

 end else if Upper>0 then begin

  // Below the smallest measured size, towards the single step
  UpperCost:=fBlockCosts[Upper].Seconds;
  if fStepCost.Samples>1 then begin
   result:=fStepCost.Seconds+(((UpperCost-fStepCost.Seconds)*(aRows-1))/(Upper-1));
  end else begin
   result:=(UpperCost*(1.0+(RowShare*(aRows-1))))/(1.0+(RowShare*(Upper-1)));
  end;

 end else if fStepCost.Samples>1 then begin
  result:=fStepCost.Seconds*(1.0+(RowShare*(aRows-1)));
 end else begin
  result:=1.0+(RowShare*(aRows-1));
 end;

end;

// A single step counts as measured from its second sample on
function TPasLLMSpeculativeTarget.StepCost:TPasLLMDouble;
begin
 if fStepCost.Samples>1 then begin
  result:=fStepCost.Seconds;
 end else begin
  result:=BlockCost(1);
 end;
end;

function TPasLLMSpeculativeTarget.BlockCostSamples(const aRows:TPasLLMInt32):TPasLLMInt32;
begin
 if (aRows>=0) and (aRows<length(fBlockCosts)) then begin
  result:=fBlockCosts[aRows].Samples;
 end else begin
  result:=0;
 end;
end;

function TPasLLMSpeculativeTarget.StepCostSamples:TPasLLMInt32;
begin
 result:=fStepCost.Samples;
end;

{ TPasLLMDrafter }

constructor TPasLLMDrafter.Create;
begin
 inherited Create;
 fContext:=nil;
 fCount:=0;
 fDraftCost:=Default(TPasLLMSpeculativeCost);
 fProbeCost:=Default(TPasLLMSpeculativeCost);
end;

destructor TPasLLMDrafter.Destroy;
begin
 fContext:=nil;
 inherited Destroy;
end;

procedure TPasLLMDrafter.Reset;
begin
 fCount:=0;
end;

procedure TPasLLMDrafter.Accept(const aTokens:array of TPasLLMInt32);
var Index:TPasLLMInt32;
begin
 if length(fContext)<(fCount+length(aTokens)) then begin
  SetLength(fContext,((fCount+length(aTokens))*2)+16);
 end;
 for Index:=0 to length(aTokens)-1 do begin
  fContext[fCount+Index]:=aTokens[Index];
 end;
 inc(fCount,length(aTokens));
end;

procedure TPasLLMDrafter.Pause;
begin
end;

procedure TPasLLMDrafter.Prepare;
begin
end;

procedure TPasLLMDrafter.RecordCost(const aTokens:TPasLLMInt32;const aSeconds:TPasLLMDouble);
begin
 if aTokens>0 then begin
  UpdateCost(fDraftCost,aSeconds/aTokens);
 end;
end;

// The first draft may include starting the drafter up, so the cost counts from the second one on
function TPasLLMDrafter.DraftCost:TPasLLMDouble;
begin
 if fDraftCost.Samples>1 then begin
  result:=fDraftCost.Seconds;
 end else begin
  result:=0.0;
 end;
end;

procedure TPasLLMDrafter.RecordProbeCost(const aSeconds:TPasLLMDouble);
begin
 UpdateCost(fProbeCost,aSeconds);
end;

function TPasLLMDrafter.StartTokens:TPasLLMInt32;
begin
 result:=0;
end;

function TPasLLMDrafter.ProbeCost:TPasLLMDouble;
begin
 if fProbeCost.Samples>0 then begin
  result:=fProbeCost.Seconds;
 end else begin
  result:=StartTokens*DraftCost;
 end;
end;

{ TPasLLMPromptLookupDrafter }

constructor TPasLLMPromptLookupDrafter.Create(const aVocabularySize:TPasLLMInt32);
begin
 inherited Create;
 fNGramMaximum:=3;
 fNGramMinimum:=1;
 fMaximumTokens:=0;
 fDraft:=TPasLLMSpeculativeDraft.Create(aVocabularySize);
end;

destructor TPasLLMPromptLookupDrafter.Destroy;
begin
 FreeAndNil(fDraft);
 inherited Destroy;
end;

function TPasLLMPromptLookupDrafter.Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft;
var Size,Start,Offset,Continuation,Available,Index,Maximum:TPasLLMInt32;
    Matches:Boolean;
begin

 result:=fDraft;
 fDraft.Clear;
 Maximum:=aMaximum;
 if (fMaximumTokens>0) and (Maximum>fMaximumTokens) then begin
  Maximum:=fMaximumTokens;
 end;
 if Maximum<1 then begin
  exit;
 end;

 // The longest n-gram first, the latest earlier occurrence of it wins
 for Size:=min(fNGramMaximum,fCount-1) downto max(1,fNGramMinimum) do begin
  for Start:=(fCount-Size)-1 downto 0 do begin

   // The window at Start against the suffix, from its end
   Matches:=true;
   for Offset:=Size-1 downto 0 do begin
    if fContext[Start+Offset]<>fContext[(fCount-Size)+Offset] then begin
     Matches:=false;
     break;
    end;
   end;

   // The tokens that followed the occurrence
   if Matches then begin
    Continuation:=Start+Size;
    Available:=min(Maximum,fCount-Continuation);
    for Index:=0 to Available-1 do begin
     fDraft.AddPointMass(fContext[Continuation+Index]);
    end;
    exit;
   end;

  end;
 end;

end;

{ TPasLLMDraftModelDrafter }

constructor TPasLLMDraftModelDrafter.Create(const aTarget:TPasLLMSpeculativeTarget);
begin
 inherited Create;
 fTarget:=aTarget;
 fHeld:=nil;
 fCountHeld:=0;
 fOffset:=0;
 fWindow:=64;
 fPaused:=false;
 fDraft:=TPasLLMSpeculativeDraft.Create(aTarget.VocabularySize);
 fOnDistribution:=nil;
 fOnRandom:=nil;
end;

destructor TPasLLMDraftModelDrafter.Destroy;
begin
 FreeAndNil(fDraft);
 fHeld:=nil;
 inherited Destroy;
end;

procedure TPasLLMDraftModelDrafter.Hold(const aToken:TPasLLMInt32);
begin
 if length(fHeld)<=fCountHeld then begin
  SetLength(fHeld,(fCountHeld*2)+16);
 end;
 fHeld[fCountHeld]:=aToken;
 inc(fCountHeld);
end;

// Brings the decoder to the context but its last token, which yields the first draft
function TPasLLMDraftModelDrafter.CatchUp:Boolean;
var Common,Limit,Index,Last,Offset:TPasLLMInt32;
begin

 result:=false;
 if fCount<1 then begin
  exit;
 end;

 // A decoder moved by someone else holds nothing known
 if fTarget.Position<>fCountHeld then begin
  if not fTarget.Rewind(0) then begin
   exit;
  end;
  fCountHeld:=0;
 end;

 // Keep the prefix shared with the context
 Last:=fCount-1;
 Limit:=max(0,min(fCountHeld,Last-fOffset));
 Common:=0;
 while (Common<Limit) and (fHeld[Common]=fContext[fOffset+Common]) do begin
  inc(Common);
 end;

 // Without a shared prefix from the beginning of the context, and after a pause from the last tokens of the window
 Offset:=fOffset;
 if Common=0 then begin
  Offset:=0;
 end;
 if fPaused and (fWindow>0) and ((Last-(Offset+Common))>fWindow) then begin
  Common:=0;
  Offset:=Last-fWindow;
 end;
 if (Common<fCountHeld) or (Offset<>fOffset) then begin
  Common:=fTarget.Resume(Common);
  if (Common<0) or ((Offset<>fOffset) and (Common<>0)) then begin
   exit;
  end;
  fCountHeld:=Common;
  fOffset:=Offset;
 end;

 // Compute what the decoder lacks, also what it went back past
 if (fOffset+fCountHeld)<Last then begin
  Index:=fOffset+fCountHeld;
  fTarget.Prefill(slice(PPasLLMInt32Array(@fContext[Index])^,Last-Index));
  while Index<Last do begin
   Hold(fContext[Index]);
   inc(Index);
  end;
 end;

 fPaused:=false;
 result:=true;

end;

procedure TPasLLMDraftModelDrafter.Pause;
begin
 fPaused:=true;
end;

// After a pause the decoder catches up here, so the decoder of the rounds sees this apart from the drafts
procedure TPasLLMDraftModelDrafter.Prepare;
begin
 if fPaused and assigned(fOnDistribution) then begin
  CatchUp;
 end;
end;

function TPasLLMDraftModelDrafter.StartTokens:TPasLLMInt32;
begin
 result:=fWindow;
end;

function TPasLLMDraftModelDrafter.Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft;
var Index,Token:TPasLLMInt32;
    Logits:PPasLLMFloatArray;
    Distribution:TPasLLMSamplerDistribution;
begin

 result:=fDraft;
 fDraft.Clear;
 if (fCount<1) or (aMaximum<1) or (not assigned(fOnDistribution)) or (not CatchUp) then begin
  exit;
 end;

 // One draft after another, each from the logits after the previous token. The state after the whole context is
 // kept, the next round goes back to it or beyond.
 Token:=fContext[fCount-1];
 for Index:=0 to aMaximum-1 do begin

  Logits:=fTarget.Advance(Token);
  Hold(Token);
  if Index=0 then begin
   fTarget.Checkpoint;
  end;

  Distribution:=fDraft.AddDistribution;
  fOnDistribution(self,Logits,Distribution);
  if Distribution.PointMass then begin
   Token:=Distribution.Token;
  end else begin
   if not assigned(fOnRandom) then begin
    raise EPasLLMSpeculative.Create('Draft model sampling without random numbers');
   end;
   Token:=Distribution.Draw(fOnRandom(self));
  end;
  fDraft.SetToken(Index,Token);

 end;

end;

{ TPasLLMSpeculativeDecoder }

constructor TPasLLMSpeculativeDecoder.Create(const aTarget:TPasLLMSpeculativeTarget;const aDrafter:TPasLLMDrafter);
begin
 inherited Create;
 fTarget:=nil;
 fDrafter:=aDrafter;
 fClient:=nil;
 fMaximumDraft:=8;
 fMinimumDraft:=1;
 fAdaptive:=true;
 fExpectedGain:=1.0;

 // A prior of 0.7 with the weight of three tested drafts, which fades within some rounds
 fAcceptedWeight:=2.1;
 fTestedWeight:=3.0;
 fRamp:=1;

 // A drafter that does not pay drafts again after some single steps
 fCountPlain:=0;
 fRoundsSinceStep:=0;
 fTokenCost:=Default(TPasLLMSpeculativeCost);

 fBlock:=nil;
 fEmitted:=nil;
 fCountEmitted:=0;
 fDistribution:=nil;
 fShadow:=nil;
 fStatistics:=Default(TPasLLMSpeculativeStatistics);
 fOnDistribution:=nil;
 fOnRandom:=nil;
 fOnContinue:=nil;
 fOnToken:=nil;
 fOnTime:=nil;
 SetTarget(aTarget);
 Adapt(0.0,0.0);
end;

destructor TPasLLMSpeculativeDecoder.Destroy;
begin
 FreeAndNil(fShadow);
 FreeAndNil(fDistribution);
 fBlock:=nil;
 fEmitted:=nil;
 inherited Destroy;
end;

procedure TPasLLMSpeculativeDecoder.SetTarget(const aValue:TPasLLMSpeculativeTarget);
begin
 fTarget:=aValue;
 if assigned(fTarget) and ((not assigned(fDistribution)) or (fDistribution.VocabularySize<>fTarget.VocabularySize)) then begin
  FreeAndNil(fShadow);
  FreeAndNil(fDistribution);
  fDistribution:=TPasLLMSamplerDistribution.Create(fTarget.VocabularySize);
  fShadow:=TPasLLMSamplerDistribution.Create(fTarget.VocabularySize);
 end;
end;

// Another drafter starts with the probes of a new one
procedure TPasLLMSpeculativeDecoder.SetDrafter(const aValue:TPasLLMDrafter);
begin
 if fDrafter<>aValue then begin
  fDrafter:=aValue;
  fCountPlain:=0;
  Adapt(0.0,0.0);
 end;
end;

procedure TPasLLMSpeculativeDecoder.SetMaximumDraft(const aValue:TPasLLMInt32);
begin
 fMaximumDraft:=max(0,aValue);
 Adapt(0.0,0.0);
end;

procedure TPasLLMSpeculativeDecoder.SetMinimumDraft(const aValue:TPasLLMInt32);
begin
 fMinimumDraft:=max(0,aValue);
 Adapt(0.0,0.0);
end;

procedure TPasLLMSpeculativeDecoder.SetAdaptive(const aValue:Boolean);
begin
 fAdaptive:=aValue;
 Adapt(0.0,0.0);
end;

function TPasLLMSpeculativeDecoder.GetAcceptanceRate:TPasLLMDouble;
begin
 if fTestedWeight>0.0 then begin
  result:=fAcceptedWeight/fTestedWeight;
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMSpeculativeDecoder.GetEmitted(const aIndex:TPasLLMInt32):TPasLLMInt32;
begin
 result:=fEmitted[aIndex];
end;

function TPasLLMSpeculativeDecoder.NextRandom:TPasLLMDouble;
begin
 if not assigned(fOnRandom) then begin
  raise EPasLLMSpeculative.Create('Speculative sampling without random numbers');
 end;
 result:=fOnRandom(self);
end;

function TPasLLMSpeculativeDecoder.Now:TPasLLMDouble;
begin
 if assigned(fOnTime) then begin
  result:=fOnTime();
 end else begin
  result:=0.0;
 end;
end;

function TPasLLMSpeculativeDecoder.DrawToken(const aDistribution:TPasLLMSamplerDistribution):TPasLLMInt32;
begin
 if aDistribution.PointMass then begin
  result:=aDistribution.Token;
 end else begin
  result:=aDistribution.Draw(NextRandom);
 end;
end;

// A drafter is cheap when one draft token takes less than two percent of a single step
// A first measurement may include the start-up of the drafter, so it is an upper bound that suffices if it is low
function TPasLLMSpeculativeDecoder.Cheap:Boolean;
const Share:TPasLLMDouble=0.02;
begin
 result:=assigned(fDrafter) and assigned(fTarget) and assigned(fOnTime) and (fDrafter.fDraftCost.Samples>0) and
         (fDrafter.fDraftCost.Seconds<(fTarget.StepCost*Share));
end;

// Whether a depth could start drafting even if every draft held, from the measured costs and the estimates between and
// past them; true while the single step or every block size is unmeasured
function TPasLLMSpeculativeDecoder.CanGain:Boolean;
var Depth,Limit:TPasLLMInt32;
    TokenCost,DraftCost,StepSpeed:TPasLLMDouble;
    Measured:Boolean;
begin
 result:=true;
 if (not assigned(fTarget)) or (not assigned(fOnTime)) or (fTarget.StepCostSamples<2) then begin
  exit;
 end;
 Measured:=false;
 for Depth:=2 to fTarget.MaximumBlock do begin
  if fTarget.BlockCostSamples(Depth)>1 then begin
   Measured:=true;
   break;
  end;
 end;
 if not Measured then begin
  exit;
 end;
 if fTokenCost.Samples>0 then begin
  TokenCost:=fTokenCost.Seconds;
 end else begin
  TokenCost:=0.0;
 end;
 if assigned(fDrafter) then begin
  DraftCost:=fDrafter.DraftCost;
 end else begin
  DraftCost:=0.0;
 end;
 StepSpeed:=1.0/(fTarget.StepCost+TokenCost);
 Limit:=min(fMaximumDraft,fTarget.MaximumBlock-1);
 for Depth:=1 to Limit do begin
  if ((Depth+1)/((fTarget.BlockCost(Depth+1)+(Depth*DraftCost))+((Depth+1)*TokenCost)))>=(StepSpeed*SpeculativeStartMargin) then begin
   exit;
  end;
 end;
 result:=false;
end;

// A round with k drafts at the acceptance rate a yields 1+a+...+a^k tokens, the drafts up to the first rejection and
// one more, for the cost of a block of k+1 rows and k draft tokens. The sampler chain and the caller take their time
// per row whose distribution the round needs, which are as many as the expected tokens. The depth with the most tokens
// per second wins. A depth of zero is a single step, taken where no depth is at least two percent faster.
procedure TPasLLMSpeculativeDecoder.Adapt(const aTested,aAccepted:TPasLLMDouble);
const Decay:TPasLLMDouble=0.9;
var Rate,Expected,Power,Speed,BestSpeed,StepSpeed,DraftCost,DeepestSpeed,TokenCost,Margin:TPasLLMDouble;
    Limit,Depth,BestDepth,RampDepth:TPasLLMInt32;
begin

 // Running counts of accepted and tested drafts, older rounds fading
 if aTested>0.0 then begin
  fAcceptedWeight:=(fAcceptedWeight*Decay)+aAccepted;
  fTestedWeight:=(fTestedWeight*Decay)+aTested;
 end;

 // The costs of the target, the drafter, the sampler chain and the caller, in units of one step while nothing was
 // measured
 if fTokenCost.Samples>0 then begin
  TokenCost:=fTokenCost.Seconds;
 end else begin
  TokenCost:=0.0;
 end;
 Limit:=fMaximumDraft;
 if assigned(fTarget) then begin
  Limit:=min(Limit,fTarget.MaximumBlock-1);
  StepSpeed:=1.0/(fTarget.StepCost+TokenCost);
 end else begin
  StepSpeed:=1.0;
 end;
 if assigned(fDrafter) then begin
  DraftCost:=fDrafter.DraftCost;
 end else begin
  DraftCost:=0.0;
 end;

 // The expected speed of every depth. The best depth is one of those the ramp allows, deeper only one doubling at a
 // time, so a rate that promises more than the rounds keep costs at most a shallow round, and a promise of the deep
 // ones does not start rounds at a depth that does not pay itself.
 Rate:=GetAcceptanceRate;
 Expected:=1.0;
 Power:=1.0;
 BestDepth:=-1;
 BestSpeed:=StepSpeed;
 DeepestSpeed:=StepSpeed;
 RampDepth:=Max(fRamp,Max(1,fMinimumDraft));
 for Depth:=1 to Limit do begin
  Power:=Power*Rate;
  Expected:=Expected+Power;
  if assigned(fTarget) then begin
   Speed:=Expected/((fTarget.BlockCost(Depth+1)+(Depth*DraftCost))+(Expected*TokenCost));
  end else begin
   Speed:=Expected/(1.0+(0.25*Depth));
  end;
  DeepestSpeed:=Speed;
  if (Depth>=fMinimumDraft) and (Depth<=RampDepth) and ((BestDepth<0) or (Speed>BestSpeed)) then begin
   BestDepth:=Depth;
   BestSpeed:=Speed;
  end;
 end;

 // A single step where drafts do not pay or no depth is allowed. Drafting again after single steps asks for more, as
 // a running rate near the margin would start rounds that lose as often as they win.
 if fDepth=0 then begin
  Margin:=SpeculativeStartMargin;
 end else begin
  Margin:=SpeculativeKeepMargin;
 end;
 if (BestDepth<0) or ((fMinimumDraft<=0) and (BestSpeed<(StepSpeed*Margin))) then begin
  BestDepth:=0;
  BestSpeed:=StepSpeed;
 end;

 // A fixed depth always drafts the most the target takes
 if fAdaptive then begin
  fDepth:=BestDepth;
  fExpectedGain:=BestSpeed/StepSpeed;
 end else begin
  fDepth:=fMaximumDraft;
  fExpectedGain:=DeepestSpeed/StepSpeed;
 end;

end;

procedure TPasLLMSpeculativeDecoder.Start(const aContext:array of TPasLLMInt32);
begin
 if assigned(fDrafter) then begin
  fDrafter.Reset;
  fDrafter.Accept(aContext);
 end;
end;

procedure TPasLLMSpeculativeDecoder.ResetStatistics;
begin
 fStatistics:=Default(TPasLLMSpeculativeStatistics);
end;

function TPasLLMSpeculativeDecoder.AcceptDraft(const aTarget,aDraft:TPasLLMSamplerDistribution;const aDraftToken:TPasLLMInt32;out aToken:TPasLLMInt32):Boolean;
var TargetProbability,DraftProbability,Coin:TPasLLMDouble;
begin
 if aTarget.PointMass then begin

  // Greedy decoding keeps a draft only where it is the token of the target
  aToken:=aTarget.Token;
  result:=aDraftToken=aTarget.Token;

 end else begin

  // Keep the draft with probability min(1,p/q)
  TargetProbability:=aTarget.Probability(aDraftToken);
  DraftProbability:=aDraft.Probability(aDraftToken);
  if not (DraftProbability>0.0) then begin
   raise EPasLLMSpeculative.Create('Draft token outside its draft distribution');
  end;
  Coin:=NextRandom;
  if (Coin*DraftProbability)<TargetProbability then begin
   aToken:=aDraftToken;
   result:=true;
  end else begin

   // Replace it with a draw from the normalized residual
   Coin:=NextRandom;
   aToken:=aTarget.DrawResidual(aDraft,Coin);
   result:=false;

  end;

 end;
end;

// One token from a single step. At a depth of zero a cheap drafter still drafts one token, and its acceptance against
// the emitted token counts as if it had been verified; an expensive drafter pauses until the next probe.
function TPasLLMSpeculativeDecoder.SingleStep(const aLastToken:TPasLLMInt32;const aIdle:Boolean):TPasLLMInt32;
var Draft:TPasLLMSpeculativeDraft;
    Rows:PPasLLMFloatArray;
    Token,ShadowToken:TPasLLMInt32;
    Start,DraftProbability,Acceptance:TPasLLMDouble;
begin

 // The shadow draft of a cheap drafter where a depth could gain, the pause of an expensive one
 ShadowToken:=-1;
 if aIdle and assigned(fDrafter) then begin
  if Cheap then begin
   if CanGain then begin
    Draft:=fDrafter.Draft(1);
    if assigned(Draft) and (Draft.Count>0) then begin
     ShadowToken:=Draft.Tokens[0];
     fShadow.Assign(Draft.Distributions[0]);
    end;
   end;
  end else begin
   fDrafter.Pause;
   inc(fCountPlain);
  end;
 end;

 // The step and the token after the pending one
 Start:=Now;
 Rows:=fTarget.Advance(aLastToken);
 if assigned(fOnTime) then begin
  fTarget.RecordStepCost(Now-Start);
 end;
 fRoundsSinceStep:=0;
 Start:=Now;
 fOnDistribution(self,@Rows^[0],fDistribution);
 Token:=DrawToken(fDistribution);

 // The probability with which the target would have kept the shadow draft
 Acceptance:=0.0;
 if ShadowToken>=0 then begin
  if fDistribution.PointMass then begin
   if ShadowToken=Token then begin
    Acceptance:=1.0;
   end;
  end else begin
   DraftProbability:=fShadow.Probability(ShadowToken);
   if DraftProbability>0.0 then begin
    Acceptance:=fDistribution.Probability(ShadowToken)/DraftProbability;
    if Acceptance>1.0 then begin
     Acceptance:=1.0;
    end;
   end;
  end;
 end;

 // The token goes on as the first one of a round
 if length(fEmitted)<1 then begin
  SetLength(fEmitted,16);
 end;
 fEmitted[0]:=Token;
 fCountEmitted:=1;
 fOnToken(self,Token);
 if assigned(fOnTime) then begin
  UpdateCost(fTokenCost,Now-Start);
 end;
 if assigned(fDrafter) then begin
  fDrafter.Accept([Token]);
 end;

 inc(fStatistics.Plain);
 inc(fStatistics.Emitted);
 // Drafting again after single steps starts at one draft
 if aIdle then begin
  fRamp:=1;
 end;
 if ShadowToken>=0 then begin
  Adapt(1.0,Acceptance);
 end else begin
  Adapt(0.0,0.0);
 end;

 result:=1;

end;

function TPasLLMSpeculativeDecoder.Step(const aLastToken:TPasLLMInt32):TPasLLMInt32;
var Draft:TPasLLMSpeculativeDraft;
    CountDrafts,Depth,RowIndex,Token,CountTested,CountAccepted:TPasLLMInt32;
    Rows:PPasLLMFloatArray;
    Accepted,Probe:Boolean;
    Start,Elapsed,Emission:TPasLLMDouble;
begin

 if (not assigned(fTarget)) or (not assigned(fOnDistribution)) or (not assigned(fOnToken)) then begin
  raise EPasLLMSpeculative.Create('Speculative decoder without target or callbacks');
 end;

 // At a depth of zero an expensive drafter drafts again once the single steps outweigh the extra cost of the probe,
 // with what the drafter took to start up again in earlier probes, and where the costs leave no depth that could gain,
 // only rarely to measure them again. Where single steps are allowed, they are measured too, as the decision compares
 // with them.
 Depth:=fDepth;
 Probe:=false;
 if (Depth=0) and assigned(fDrafter) and (fMaximumDraft>0) and (not Cheap) then begin
  Depth:=min(fMaximumDraft,SpeculativeProbeDepth);
  Elapsed:=((fTarget.BlockCost(Depth+1)+(Depth*fDrafter.DraftCost))+fDrafter.ProbeCost)-fTarget.StepCost;
  if ((fCountPlain*fTarget.StepCost)>=(SpeculativeProbeRatio*Elapsed)) and
     ((fCountPlain>=SpeculativeRecheckInterval) or CanGain) then begin
   Probe:=true;
   fCountPlain:=0;
   inc(fStatistics.Probes);
  end else begin
   Depth:=0;
  end;
 end else if (Depth>0) and fAdaptive and (fMinimumDraft<=0) and
             ((fTarget.StepCostSamples<2) or (fRoundsSinceStep>=SpeculativeStepInterval)) then begin
  Depth:=0;
 end;

 // Drafts up to the depth, within the block the target takes at its position
 Depth:=min(Depth,fTarget.MaximumBlock-1);
 CountDrafts:=0;
 Draft:=nil;
 if assigned(fDrafter) and (Depth>0) then begin
  // The start-up after a pause is part of what a probe costs
  Start:=Now;
  fDrafter.Prepare;
  if Probe and assigned(fOnTime) then begin
   fDrafter.RecordProbeCost(Now-Start);
  end;
  Start:=Now;
  Draft:=fDrafter.Draft(Depth);
  if assigned(Draft) then begin
   CountDrafts:=min(Draft.Count,Depth);
  end;
  if assigned(fOnTime) then begin
   fDrafter.RecordCost(max(1,CountDrafts),Now-Start);
  end;
 end;

 // Without drafts a single step
 if CountDrafts=0 then begin
  result:=SingleStep(aLastToken,(fDepth=0) and (not Probe));
  exit;
 end;

 // The pending token and the drafts as one block
 if length(fBlock)<(CountDrafts+1) then begin
  SetLength(fBlock,(CountDrafts*2)+16);
 end;
 fBlock[0]:=aLastToken;
 for RowIndex:=0 to CountDrafts-1 do begin
  fBlock[RowIndex+1]:=Draft.Tokens[RowIndex];
 end;
 Start:=Now;
 Rows:=fTarget.Verify(slice(PPasLLMInt32Array(@fBlock[0])^,CountDrafts+1));
 Elapsed:=Now-Start;

 // Accepted drafts, then the replacement of the first rejected one or the bonus token behind the last
 fCountEmitted:=0;
 CountTested:=0;
 CountAccepted:=0;
 Emission:=Now;
 for RowIndex:=0 to CountDrafts do begin

  // The caller may stop between two tokens as between two single steps
  if (RowIndex>0) and assigned(fOnContinue) and (not fOnContinue(self)) then begin
   inc(fStatistics.Stopped);
   break;
  end;

  // The distribution of this row with the history up to it, then the decision on its draft
  if RowIndex<CountDrafts then begin
   fOnDistribution(self,fTarget.RowLogits(Rows,RowIndex),fDistribution);
   Accepted:=AcceptDraft(fDistribution,Draft.Distributions[RowIndex],Draft.Tokens[RowIndex],Token);
   inc(CountTested);
   if Accepted then begin
    inc(CountAccepted);
   end;
  end else begin
   // The bonus token from the row behind the last accepted draft
   fOnDistribution(self,fTarget.RowLogits(Rows,CountDrafts),fDistribution);
   Token:=DrawToken(fDistribution);
   Accepted:=false;
  end;

  // Hand the token on, the row of its predecessor now belongs to the sequence
  if length(fEmitted)<=fCountEmitted then begin
   SetLength(fEmitted,(fCountEmitted*2)+16);
  end;
  fEmitted[fCountEmitted]:=Token;
  inc(fCountEmitted);
  if not fOnToken(self,Token) then begin
   if Accepted then begin
    inc(fStatistics.Stopped);
   end;
   break;
  end;
  if not Accepted then begin
   break;
  end;

 end;

 // Each emitted token took the distribution of one row
 if assigned(fOnTime) and (fCountEmitted>0) then begin
  UpdateCost(fTokenCost,(Now-Emission)/fCountEmitted);
 end;

 // Pass the tokens to the drafter, then keep the rows of the emitted tokens; a drafter that follows the rows of the
 // target thus knows their tokens
 if assigned(fDrafter) then begin
  fDrafter.Accept(slice(PPasLLMInt32Array(@fEmitted[0])^,fCountEmitted));
 end;
 Start:=Now;
 fTarget.Commit(fCountEmitted);
 if assigned(fOnTime) then begin
  fTarget.RecordBlockCost(CountDrafts+1,Elapsed+(Now-Start));
 end;

 // Counters and the depth of the next round
 inc(fRoundsSinceStep);
 inc(fStatistics.Rounds);
 inc(fStatistics.Drafted,CountDrafts);
 inc(fStatistics.Tested,CountTested);
 inc(fStatistics.Accepted,CountAccepted);
 inc(fStatistics.Emitted,fCountEmitted);

 // The acceptance before a probe is old and counts half
 if Probe then begin
  fAcceptedWeight:=fAcceptedWeight*0.5;
  fTestedWeight:=fTestedWeight*0.5;
 end;

 // A round of the whole depth whose drafts all held allows twice the depth, a rejected draft one more than held
 if (CountDrafts=Depth) and (CountAccepted=CountDrafts) then begin
  fRamp:=Max(fRamp,Min(Max(1,fMaximumDraft),2*Depth));
 end else if CountAccepted<CountTested then begin
  fRamp:=CountAccepted+1;
 end;

 // A draft shorter than the depth ends the round after its last token as a rejection would, so the rate counts the
 // missing draft as tested: the rate is that of a round going on past a position, which the expected count of
 // tokens of a depth needs
 if (CountDrafts<Depth) and (CountAccepted=CountDrafts) and (fCountEmitted=(CountDrafts+1)) then begin
  Adapt(CountTested+1,CountAccepted);
 end else begin
  Adapt(CountTested,CountAccepted);
 end;

 result:=fCountEmitted;

end;

end.
