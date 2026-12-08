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
unit PasLLM.Language.Speculative;
{$i PasLLM.inc}

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Arch.Language,
     PasLLM.Language.Session,
     PasLLM.Speculative;

type { TPasLLMLanguageSpeculativeTarget }

     // A language session as target of speculative decoding. Verify is VerifyBlock and keeps its rows of logits,
     // Commit keeps the accepted rows without computing them again. Advance is a single step and Prefill runs through
     // the prompt blocks of the session. Resume goes back by shortening plain attention or through the snapshots of
     // the session, Checkpoint takes one where the decoder has recurrent state.
     TPasLLMLanguageSpeculativeTarget=class(TPasLLMSpeculativeTarget)
      private
       fSession:TPasLLMLanguageSession;
       fVocabularySize:TPasLLMInt32;
       fContextLimit:TPasLLMInt32;
       fRows:TPasLLMFloatDynamicArrayDynamicArray;
       fLogits:TPasLLMFloatDynamicArray;
      public
       constructor Create(const aSession:TPasLLMLanguageSession;const aVocabularySize,aContextLimit:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       function VocabularySize:TPasLLMInt32; override;
       function Position:TPasLLMInt32; override;
       function MaximumBlock:TPasLLMInt32; override;
       function Verify(const aTokens:array of TPasLLMInt32):PPasLLMFloatArray; override;
       function RowLogits(const aRows:PPasLLMFloatArray;const aRow:TPasLLMInt32):PPasLLMFloatArray; override;
       procedure Commit(const aCount:TPasLLMInt32); override;
       procedure Prefill(const aTokens:array of TPasLLMInt32); override;
       function Rewind(const aPosition:TPasLLMInt32):Boolean; override;
       function Resume(const aPosition:TPasLLMInt32):TPasLLMInt32; override;
       function Advance(const aToken:TPasLLMInt32):PPasLLMFloatArray; override;
       procedure Checkpoint; override;
      public
       property Session:TPasLLMLanguageSession read fSession;
     end;

implementation

{ TPasLLMLanguageSpeculativeTarget }

constructor TPasLLMLanguageSpeculativeTarget.Create(const aSession:TPasLLMLanguageSession;const aVocabularySize,aContextLimit:TPasLLMInt32);
begin
 inherited Create;
 if (not assigned(aSession)) or (aVocabularySize<1) or (aContextLimit<1) then begin
  raise EArgumentException.Create('Speculative language target without session, vocabulary or context');
 end;
 fSession:=aSession;
 fVocabularySize:=aVocabularySize;
 fContextLimit:=aContextLimit;
 fRows:=nil;
 fLogits:=nil;
end;

destructor TPasLLMLanguageSpeculativeTarget.Destroy;
begin
 fRows:=nil;
 fLogits:=nil;
 inherited Destroy;
end;

function TPasLLMLanguageSpeculativeTarget.VocabularySize:TPasLLMInt32;
begin
 result:=fVocabularySize;
end;

function TPasLLMLanguageSpeculativeTarget.Position:TPasLLMInt32;
begin
 result:=fSession.Count;
end;

// A verification block of the session, within the context
function TPasLLMLanguageSpeculativeTarget.MaximumBlock:TPasLLMInt32;
begin
 result:=min(PasLLMVerifyBlockLimit,max(1,fContextLimit-fSession.Count));
end;

function TPasLLMLanguageSpeculativeTarget.Verify(const aTokens:array of TPasLLMInt32):PPasLLMFloatArray;
var Row:TPasLLMInt32;
begin
 fSession.VerifyBlock(aTokens,fRows);
 if length(fRows)<>length(aTokens) then begin
  raise EPasLLMSpeculative.Create('Verification returned another number of rows');
 end;
 for Row:=0 to length(fRows)-1 do begin
  if length(fRows[Row])<>fVocabularySize then begin
   raise EPasLLMSpeculative.Create('Verification row of another vocabulary');
  end;
 end;
 result:=@fRows[0][0];
end;

// The rows of a verification are arrays of their own, which are handed out without copying them
function TPasLLMLanguageSpeculativeTarget.RowLogits(const aRows:PPasLLMFloatArray;const aRow:TPasLLMInt32):PPasLLMFloatArray;
begin
 result:=@fRows[aRow][0];
end;

procedure TPasLLMLanguageSpeculativeTarget.Commit(const aCount:TPasLLMInt32);
begin
 fSession.Commit(aCount);
 fRows:=nil;
end;

// Prompt blocks where the decoder has them, otherwise single steps
procedure TPasLLMLanguageSpeculativeTarget.Prefill(const aTokens:array of TPasLLMInt32);
var Index,Count:TPasLLMInt32;
    Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 Index:=0;
 while Index<length(aTokens) do begin
  Count:=min(length(aTokens)-Index,max(1,fSession.PromptBlockSize));
  if Count>1 then begin
   fSession.TokenBlock(slice(PPasLLMInt32Array(@aTokens[Index])^,Count),Rows);
  end else begin
   fSession.Token(aTokens[Index]);
  end;
  inc(Index,Count);
 end;
end;

// The session recomputes what lies between its resume point and the position
function TPasLLMLanguageSpeculativeTarget.Rewind(const aPosition:TPasLLMInt32):Boolean;
begin
 result:=(aPosition>=0) and (aPosition<=fSession.Count);
 if result then begin
  fSession.Seek(aPosition);
 end;
end;

function TPasLLMLanguageSpeculativeTarget.Resume(const aPosition:TPasLLMInt32):TPasLLMInt32;
begin
 if (aPosition>=0) and (aPosition<=fSession.Count) then begin
  result:=fSession.Rewind(aPosition);
 end else begin
  result:=-1;
 end;
end;

function TPasLLMLanguageSpeculativeTarget.Advance(const aToken:TPasLLMInt32):PPasLLMFloatArray;
begin
 fSession.Token(aToken);
 fLogits:=fSession.Logits;
 if length(fLogits)<>fVocabularySize then begin
  raise EPasLLMSpeculative.Create('Single step logits of another vocabulary');
 end;
 result:=@fLogits[0];
end;

procedure TPasLLMLanguageSpeculativeTarget.Checkpoint;
begin
 if fSession.NeedsCheckpoints then begin
  fSession.Checkpoint(false);
 end;
end;

end.
