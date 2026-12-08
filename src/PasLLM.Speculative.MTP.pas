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
unit PasLLM.Speculative.MTP;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Arch.MTP,PasLLM.Speculative;

type { TPasLLMMTPDrafter }

     TPasLLMMTPDrafter=class(TPasLLMDrafter)
      private
       fHead:TPasLLMMTPHead;
       fPrivateOutput:boolean;
       fDraft:TPasLLMSpeculativeDraft;
       fHidden:TPasLLMFloatDynamicArray;
       fAhead:TPasLLMInt32DynamicArray;
       fObserved,fNextRope:TPasLLMInt32;
       fOnDistribution:TPasLLMSpeculativeOnDistribution;
       fOnRandom:TPasLLMSpeculativeOnRandom;
       function Draw(const aLogits:TPasLLMFloatDynamicArray;const aIndex:TPasLLMInt32):TPasLLMInt32;
      public
       // Takes ownership of the head. Its file and weights must outlive the drafter.
       constructor Create(const aHead:TPasLLMMTPHead;const aVocabularySize:TPasLLMInt32;const aPrivateOutput:boolean=true); reintroduce;
       destructor Destroy; override;
       procedure Reset; override;
       procedure Accept(const aTokens:array of TPasLLMInt32); override;
       // Only committed target rows, in order, following Start. Position zero is the first target token.
       procedure Observe(const aPosition,aToken:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray;
                         const aRotaryPosition:TPasLLMInt32=-1);
       function Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft; override;
       procedure WarmHead(const aToken,aRope:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
       property Observed:TPasLLMInt32 read fObserved;
       property OnDistribution:TPasLLMSpeculativeOnDistribution read fOnDistribution write fOnDistribution;
       property OnRandom:TPasLLMSpeculativeOnRandom read fOnRandom write fOnRandom;
     end;

     TPasLLMMTPWindowRow=record
      Position:TPasLLMInt32;
      Token:TPasLLMInt32;
      Rope:TPasLLMInt32;
      Hidden:TPasLLMFloatDynamicArray;
     end;
     PPasLLMMTPWindowRow=^TPasLLMMTPWindowRow;

     TPasLLMMTPWindowRows=array of TPasLLMMTPWindowRow;

     { TPasLLMMTPWindowDrafter }

     // Drafts with a prediction head that starts from the most recent rows of the target. Every row the target keeps
     // arrives through Observe at its context position and stays in a ring of the last aWindow rows. While the head
     // follows the target, the rows go on to it. At the start, after a long pause and after a gap or a rewind, the head
     // starts again from the ring, so a long prompt costs one head step per row of the window only. A pause ends the
     // following only after as many rounds without drafts as the window has rows: following costs one head step per
     // round, a start up to one per row, so a short pause costs at most what a start would.
     TPasLLMMTPWindowDrafter=class(TPasLLMDrafter)
      private
       fDrafter:TPasLLMMTPDrafter;
       fRows:TPasLLMMTPWindowRows;
       fFollowing:Boolean;
       fStart:TPasLLMInt32; // Context position of the first row the head took
       fNext:TPasLLMInt32;  // Context position of the next row the head takes
       fIdle:TPasLLMInt32;  // Rounds without drafts since the last draft while the head follows
       fRestarts:TPasLLMInt64;
       function Restart:Boolean;
       function PrimeWindow(const aFirst,aLast:TPasLLMInt32):boolean;
      public
       // Takes ownership of the drafter
       constructor Create(const aDrafter:TPasLLMMTPDrafter;const aWindow:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Reset; override;
       procedure Accept(const aTokens:array of TPasLLMInt32); override;
       procedure Pause; override;
       procedure Prepare; override;
       function StartTokens:TPasLLMInt32; override;
       function Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft; override;
       // A row the target keeps, with the state its prediction head reads after it
       procedure Observe(const aPosition,aToken,aRope:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
       property Drafter:TPasLLMMTPDrafter read fDrafter;
       property Following:Boolean read fFollowing;
       // Starts of the head from the ring so far
       property Restarts:TPasLLMInt64 read fRestarts;
     end;

implementation

uses Math;

{ TPasLLMMTPDrafter }

constructor TPasLLMMTPDrafter.Create(const aHead:TPasLLMMTPHead;const aVocabularySize:TPasLLMInt32;const aPrivateOutput:boolean);
begin

 inherited Create;

 fHead:=aHead;
 fPrivateOutput:=aPrivateOutput;
 if (not assigned(fHead)) or (aVocabularySize<1) then begin
  raise EArgumentException.Create('Missing MTP head or vocabulary');
 end;

 fDraft:=TPasLLMSpeculativeDraft.Create(aVocabularySize);
 fHead.Truncate(0);

end;

destructor TPasLLMMTPDrafter.Destroy;
begin

 FreeAndNil(fDraft);
 FreeAndNil(fHead);

 inherited Destroy;

end;

// Materialize private projections on the session's execution thread. A tied output is already on the target path.
procedure TPasLLMMTPDrafter.WarmHead(const aToken,aRope:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
var Hidden,Logits:TPasLLMFloatDynamicArray;
begin

 if fHead.Count=0 then begin
  fHead.Step(aToken,aRope,aHidden,fPrivateOutput,Hidden,Logits);
  fHead.Truncate(0);
 end;

end;

procedure TPasLLMMTPDrafter.Reset;
begin

 inherited Reset;

 fHead.Truncate(0);
 fHidden:=nil;
 fAhead:=nil;
 fObserved:=0;
 fNextRope:=0;
 fDraft.Clear;

end;

procedure TPasLLMMTPDrafter.Accept(const aTokens:array of TPasLLMInt32);
var Ahead,Matched,Index:TPasLLMInt32;
begin

 if length(aTokens)>high(TPasLLMInt32)-Count then begin
  raise ERangeError.Create('MTP context exceeds the position range');
 end;

 // A target Commit may have delivered the verified rows before P49a calls Accept.
 Ahead:=max(0,fObserved-Count);
 Matched:=min(Ahead,length(aTokens));
 for Index:=0 to high(aTokens) do begin
  if (aTokens[Index]<0) or (aTokens[Index]>=fDraft.VocabularySize) or
     ((Index<Matched) and (aTokens[Index]<>fAhead[Index])) then begin
   raise EArgumentException.Create('Accepted token differs from the MTP target context');
  end;
 end;

 inherited Accept(aTokens);

 if (Matched>0) and (Matched<Ahead) then begin
  Move(fAhead[Matched],fAhead[0],(Ahead-Matched)*SizeOf(TPasLLMInt32));
 end;

end;

procedure TPasLLMMTPDrafter.Observe(const aPosition,aToken:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray;
                                    const aRotaryPosition:TPasLLMInt32);
var Ahead,Rope:TPasLLMInt32;
    Hidden,Predicted,Logits:TPasLLMFloatDynamicArray;
begin

 Rope:=aRotaryPosition;
 if Rope=-1 then begin
  Rope:=fNextRope;
 end;
 if (Rope<0) or (Rope=high(TPasLLMInt32)) or
    (aPosition<>fObserved) or (aPosition=high(TPasLLMInt32)) or (length(aHidden)=0) or
    (aToken<0) or (aToken>=fDraft.VocabularySize) then begin
  raise EArgumentException.Create('Invalid confirmed MTP row');
 end;
 if (aPosition<Count) and (Context[aPosition]<>aToken) then begin
  raise EArgumentException.Create('Observed token differs from the MTP target context');
 end;

 Hidden:=copy(aHidden);
 Ahead:=aPosition-Count;
 if Ahead>=0 then begin
  if Ahead>=length(fAhead) then begin
   SetLength(fAhead,min(Int64(high(TPasLLMInt32)),(Int64(Ahead)*2)+16));
  end;
  fAhead[Ahead]:=aToken;
 end;

 // Each confirmed pair advances the private cache once. The trunk supplies the state for the next pair.
 if aPosition>0 then begin
  try
   fHead.Step(aToken,Rope,fHidden,false,Predicted,Logits);
  except
   Reset;
   raise;
  end;
 end;

 fHidden:=Hidden;
 fNextRope:=Rope+1;
 inc(fObserved);

end;

function TPasLLMMTPDrafter.Draw(const aLogits:TPasLLMFloatDynamicArray;const aIndex:TPasLLMInt32):TPasLLMInt32;
var Index:TPasLLMInt32;
    Distribution:TPasLLMSamplerDistribution;
begin

 if length(aLogits)<>fDraft.VocabularySize then begin
  raise ERangeError.Create('MTP logits do not match the target vocabulary');
 end;

 if assigned(fOnDistribution) then begin

  Distribution:=fDraft.AddDistribution;
  fOnDistribution(self,PPasLLMFloatArray(@aLogits[0]),Distribution);
  if Distribution.PointMass then begin
   result:=Distribution.Token;
  end else begin
   if not assigned(fOnRandom) then begin
    raise EPasLLMSpeculative.Create('MTP sampling without random numbers');
   end;
   result:=Distribution.Draw(fOnRandom(self));
  end;
  fDraft.SetToken(aIndex,result);

 end else begin

  result:=0;
  for Index:=1 to high(aLogits) do begin
   if aLogits[Index]>aLogits[result] then begin
    result:=Index;
   end;
  end;
  fDraft.AddPointMass(result);

 end;

end;

function TPasLLMMTPDrafter.Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft;
var Index,Token,Prefix:TPasLLMInt32;
    Previous,Hidden,Logits:TPasLLMFloatDynamicArray;
begin

 result:=fDraft;
 result.Clear;
 if (aMaximum<1) or (fObserved=0) or (Count-fObserved<>1) then begin
  exit;
 end;
 if (aMaximum>high(TPasLLMInt32)-fObserved) or (aMaximum>high(TPasLLMInt32)-fNextRope) then begin
  raise ERangeError.Create('MTP draft exceeds the position range');
 end;

 Prefix:=fHead.Count;
 Token:=Context[fObserved];
 Previous:=fHidden;
 try

  // The pending token and the last confirmed target state predict the first proposal.
  for Index:=0 to aMaximum-1 do begin
   fHead.Step(Token,fNextRope+Index,Previous,true,Hidden,Logits);
   Token:=Draw(Logits,Index);
   Previous:=Hidden;
  end;

 finally

  // Even an accepted proposal is teacher-forced with the target state before the next round.
  if fHead.Count>=Prefix then begin
   fHead.Truncate(Prefix);
  end else begin
   Reset;
  end;

 end;

end;

{ TPasLLMMTPWindowDrafter }

constructor TPasLLMMTPWindowDrafter.Create(const aDrafter:TPasLLMMTPDrafter;const aWindow:TPasLLMInt32);
var Index:TPasLLMInt32;
begin

 inherited Create;

 if not assigned(aDrafter) then begin
  raise EArgumentException.Create('Missing MTP drafter');
 end;
 fDrafter:=aDrafter;

 SetLength(fRows,max(1,aWindow));
 for Index:=0 to length(fRows)-1 do begin
  fRows[Index].Position:=-1;
  fRows[Index].Token:=-1;
  fRows[Index].Rope:=0;
  fRows[Index].Hidden:=nil;
 end;
 fFollowing:=false;
 fStart:=0;
 fNext:=0;
 fIdle:=0;
 fRestarts:=0;

end;

destructor TPasLLMMTPWindowDrafter.Destroy;
begin
 FreeAndNil(fDrafter);
 fRows:=nil;
 inherited Destroy;
end;

procedure TPasLLMMTPWindowDrafter.Reset;
begin
 inherited Reset;
 fDrafter.Reset;
 fFollowing:=false;
end;

procedure TPasLLMMTPWindowDrafter.Accept(const aTokens:array of TPasLLMInt32);
begin
 inherited Accept(aTokens);
 if fFollowing then begin
  fDrafter.Accept(aTokens);
 end;
end;

procedure TPasLLMMTPWindowDrafter.Pause;
begin
 if fFollowing then begin
  inc(fIdle);
  if fIdle>=length(fRows) then begin
   fFollowing:=false;
  end;
 end;
end;

// The ring keeps the newest row of every position modulo its size. A row goes on to a following head only in order
// and with a token of the context; anything else ends the following until the next restart.
procedure TPasLLMMTPWindowDrafter.Observe(const aPosition,aToken,aRope:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
var Row:PPasLLMMTPWindowRow;
begin

 if (aPosition<0) or (length(aHidden)=0) then begin
  raise EArgumentException.Create('Invalid MTP target row');
 end;
 Row:=@fRows[aPosition mod length(fRows)];
 Row^.Position:=aPosition;
 Row^.Token:=aToken;
 Row^.Rope:=aRope;
 Row^.Hidden:=copy(aHidden);

 if fFollowing then begin
  if (aPosition=fNext) and (aPosition<Count) and (Context[aPosition]=aToken) then begin
   fDrafter.Observe(aPosition-fStart,aToken,Row^.Hidden,aRope);
   inc(fNext);
  end else begin
   fFollowing:=false;
  end;
 end;

end;

// A confirmed pair uses the preceding target state and the following token and rotary position.
function TPasLLMMTPWindowDrafter.PrimeWindow(const aFirst,aLast:TPasLLMInt32):boolean;
var Tokens,Rope:TPasLLMInt32DynamicArray;
    Previous:TPasLLMFloatDynamicArrayDynamicArray;
    Index,Pairs:TPasLLMInt32;
    Row:PPasLLMMTPWindowRow;
begin

 Pairs:=aLast-aFirst;
 if Pairs<2 then begin
  result:=false;
  exit;
 end;
 SetLength(Tokens,Pairs);
 SetLength(Rope,Pairs);
 SetLength(Previous,Pairs);
 Row:=@fRows[aFirst mod length(fRows)];
 for Index:=0 to Pairs-1 do begin
  if (Row^.Rope<0) or (Row^.Rope=high(TPasLLMInt32)) then begin
   result:=false;
   exit;
  end;
  Previous[Index]:=Row^.Hidden;
  Row:=@fRows[(aFirst+Index+1) mod length(fRows)];
  Tokens[Index]:=Row^.Token;
  Rope[Index]:=Row^.Rope;
 end;
 if (Row^.Rope<0) or (Row^.Rope=high(TPasLLMInt32)) then begin
  result:=false;
  exit;
 end;

 result:=fDrafter.fHead.TryPrime(Tokens,Rope,Previous);
 if result then begin
  fDrafter.fHidden:=Row^.Hidden;
  fDrafter.fObserved:=Pairs+1;
  fDrafter.fNextRope:=Row^.Rope+1;
 end;

end;

// Starts the head again from the newest unbroken run of ring rows that match the context and end with the row before
// its last, pending token
function TPasLLMMTPWindowDrafter.Restart:Boolean;
var First,Last,Position:TPasLLMInt32;
    Tokens:TPasLLMInt32DynamicArray;
    Row:PPasLLMMTPWindowRow;
begin

 result:=false;
 fFollowing:=false;
 Tokens:=Context;
 Last:=Count-2;
 if Last<0 then begin
  exit;
 end;

 // The run of rows back from the last one
 First:=Last+1;
 Position:=Last;
 while (Position>=0) and (Position>(Last-length(fRows))) do begin
  Row:=@fRows[Position mod length(fRows)];
  if (Row^.Position<>Position) or (Row^.Token<>Tokens[Position]) then begin
   break;
  end;
  First:=Position;
  dec(Position);
 end;
 if First>Last then begin
  exit;
 end;

 // The head takes the run and the pending token as its whole context
 fDrafter.Reset;
 fDrafter.Accept(slice(PPasLLMInt32Array(@Tokens[First])^,Count-First));
 if not PrimeWindow(First,Last) then begin
  for Position:=First to Last do begin
   Row:=@fRows[Position mod length(fRows)];
   fDrafter.Observe(Position-First,Row^.Token,Row^.Hidden,Row^.Rope);
  end;
 end;
 fStart:=First;
 fNext:=Last+1;
 fIdle:=0;
 fFollowing:=true;
 inc(fRestarts);
 result:=true;

end;

// The head starts from the ring before the draft, so that the start does not count as drafting
procedure TPasLLMMTPWindowDrafter.Prepare;
begin
 if (not fFollowing) or (fNext<>(Count-1)) then begin
  Restart;
 end;
end;

function TPasLLMMTPWindowDrafter.StartTokens:TPasLLMInt32;
begin
 result:=length(fRows);
end;

function TPasLLMMTPWindowDrafter.Draft(const aMaximum:TPasLLMInt32):TPasLLMSpeculativeDraft;
begin
 fIdle:=0;
 if ((not fFollowing) or (fNext<>(Count-1))) and (not Restart) then begin
  result:=fDrafter.Draft(0);
 end else begin
  result:=fDrafter.Draft(aMaximum);
 end;
end;

end.
