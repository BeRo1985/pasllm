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
unit PasLLM.Arch.MTP;
{$i PasLLM.inc}

interface

uses SysUtils,PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type { TPasLLMMTPHead }
     // Each private cache row pairs a token with the previous target or prediction state in its family's representation.
     TPasLLMMTPHead=class
      protected
       fCount:TPasLLMInt32;
       fWeights:TPasLLMLanguageWeights;
       fConfig:TPasJSONItemObject;
       procedure DoStep(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                        const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray); virtual; abstract;
       procedure DoTruncate(const aCount:TPasLLMInt32); virtual; abstract;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); virtual;
       destructor Destroy; override;
       class function Available(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject):boolean; virtual; abstract;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                      const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray);
       procedure Truncate(const aCount:TPasLLMInt32);
       function TryPrime(const aTokens,aRope:TPasLLMInt32DynamicArray;
                         const aPrevious:TPasLLMFloatDynamicArrayDynamicArray):boolean; virtual;
       property Count:TPasLLMInt32 read fCount;
     end;

     TPasLLMMTPHeadClass=class of TPasLLMMTPHead;

implementation

{ TPasLLMMTPHead }

constructor TPasLLMMTPHead.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
begin

 inherited Create;

 if (not assigned(aWeights)) or (not assigned(aConfig)) then begin
  raise EArgumentException.Create('Missing MTP weights or configuration');
 end;
 fWeights:=aWeights;
 fConfig:=aConfig;

end;

destructor TPasLLMMTPHead.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMMTPHead.Step(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                              const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray);
begin

 if (aToken<0) or (aPosition<0) or (length(aPrevious)=0) or (fCount=high(TPasLLMInt32)) then begin
  raise ERangeError.Create('Invalid MTP input row');
 end;

 // A failed layer may already have appended its keys or partially updated its indexer.
 try
  DoStep(aToken,aPosition,aPrevious,aNeedLogits,aHidden,aLogits);
  if (length(aHidden)=0) or (aNeedLogits and (length(aLogits)=0)) then begin
   raise EInvalidOpException.Create('Missing MTP prediction');
  end;
  inc(fCount);
 except
  DoTruncate(0);
  fCount:=0;
  raise;
 end;

end;

function TPasLLMMTPHead.TryPrime(const aTokens,aRope:TPasLLMInt32DynamicArray;
                                 const aPrevious:TPasLLMFloatDynamicArrayDynamicArray):boolean;
begin
 result:=false;
end;

procedure TPasLLMMTPHead.Truncate(const aCount:TPasLLMInt32);
begin

 if (aCount<0) or (aCount>fCount) then begin
  raise ERangeError.Create('Invalid MTP cache prefix');
 end;
 if aCount<fCount then begin
  DoTruncate(aCount);
  fCount:=aCount;
 end;

end;

end.
